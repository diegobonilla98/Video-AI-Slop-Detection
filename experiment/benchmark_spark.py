"""Profile the deployed PE-AV classifier with its original inference entry point."""
import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiment import classify_short as classifier
from experiment.embed_pe_av import MODEL_CACHE, REVISION, save_npz
from experiment.inspect_dataset import RESULTS, SHORTS


def manifest(path):
    if path.exists():
        return json.loads(path.read_text())
    with (RESULTS / "slop_probability_predictions.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    # Stable random sample stratified on the existing outer folds.
    order = lambda row: hashlib.sha256(row["id"].encode()).hexdigest()
    folds = sorted({row["outer_fold"] for row in rows})
    sample = [r["id"] for fold in folds for r in
              sorted((r for r in rows if r["outer_fold"] == fold), key=order)[:6]]
    result = {"sample": sample, "all": [r["id"] for r in rows]}
    path.write_text(json.dumps(result, indent=2))
    return result


def summarize(rows, load_ms, cold_ms, use_cuda):
    return {
        "clip_count": len(rows),
        "load_ms": load_ms,
        "process_start_to_first_result_ms": cold_ms,
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if use_cuda else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if use_cuda else None,
        "warm_ms": {key: dict(zip(("p50", "p95"), np.percentile([r[key] for r in rows], [50, 95])))
                    for key in ("ingest", "decode", "preprocess", "encoder", "scoring", "total")},
    }


def run(args):
    destination = args.output
    destination.mkdir(parents=True, exist_ok=True)
    ids = manifest(destination.parent / "manifest.json")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    use_cuda = args.device == "cuda"
    if torch.cuda.is_available() != use_cuda:
        raise RuntimeError("For CPU, launch with CUDA_VISIBLE_DEVICES disabled")
    synchronize = torch.cuda.synchronize if use_cuda else lambda: None
    clock = time.perf_counter
    started = clock()
    model, processor, _, dtype = classifier.load_encoder()
    synchronize()
    load_ms = (clock() - started) * 1000
    captured = {}
    stages = {}

    def timed(func, key, capture=None):
        @wraps(func)
        def wrapper(*args, **kwargs):
            synchronize()
            start = clock()
            output = func(*args, **kwargs)
            synchronize()
            stages[key] = stages.get(key, 0.) + (clock() - start) * 1000
            if capture:
                captured.update(capture(output))
            return output
        return wrapper

    class BatchTransfer:
        def __init__(self, batch):
            self.batch = batch

        def to(self, *args, **kwargs):
            return timed(self.batch.to, "preprocess")(*args, **kwargs)

    def preprocess(func):
        wrapped = timed(func, "preprocess")
        return lambda *a, **k: BatchTransfer(wrapped(*a, **k))

    def measure(clip):
        stages.clear()
        captured.clear()
        path = SHORTS / (clip + ".mp4")
        start = clock()
        path.stat()
        ingest = (clock() - start) * 1000
        start = clock()
        result = classifier.analyze(path, include_evidence=True)
        total = (clock() - start) * 1000
        encoder = stages["embed"] - stages["preprocess"]
        return {"id": clip, "ingest": ingest, "decode": stages["decode"],
                "preprocess": stages["preprocess"], "encoder": encoder,
                "scoring": total - stages["decode"] - stages["embed"], "total": total + ingest,
                **{k: v for k, v in result.items() if k not in ("video", "excerpt_evidence")}}

    with (
        patch.object(processor, "video_processor", preprocess(processor.video_processor)),
        patch.object(processor, "feature_extractor", preprocess(processor.feature_extractor)),
        patch.object(classifier, "decode_windows", timed(classifier.decode_windows, "decode")),
        patch.object(classifier, "encode_windows", timed(classifier.encode_windows, "embed", lambda x: x)),
        patch.object(classifier, "encode_video_windows",
                     timed(classifier.encode_video_windows, "embed", lambda x: {"video": x})),
    ):
        cold = measure(ids["sample"][0])
        cold_ms = ((time.time() - args.launch_epoch) * 1000
                   if args.launch_epoch else (clock() - started) * 1000)
        rows = [measure(clip) for clip in ids["sample"][:args.limit]]
        with (destination / "timings.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=cold)
            writer.writeheader()
            writer.writerow(cold)
            writer.writerows(rows)
        model_dir = MODEL_CACHE / "models--facebook--pe-av-large" / "snapshots" / REVISION
        snapshot_bytes = sum(p.stat().st_size for p in model_dir.iterdir() if p.is_file())
        metadata = summarize(rows, load_ms, cold_ms, use_cuda)
        metadata.update(device=args.device, dtype=str(dtype), threads=args.threads, batch_size_clips=1,
                        machine=platform.node(), platform=platform.platform(), checkpoint_revision=REVISION,
                        package_versions={p: version(p) for p in ("torch", "transformers", "av", "numpy",
                                                                   "scikit-learn")},
                        snapshot_bytes=snapshot_bytes, classifier_bytes=classifier.MODEL_PATH.stat().st_size,
                        git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                        checkpoint_peaks_note="CUDA allocator and process RSS overlap on the GB10 unified memory",
                        cold_note="Fresh process and model load, OS filesystem cache was not flushed")
        (destination / "benchmark.json").write_text(json.dumps(metadata, indent=2))
        print(json.dumps(metadata), flush=True)
        if args.all:
            features = destination / "features"
            features.mkdir(exist_ok=True)
            for i, clip in enumerate(ids["all"], 1):
                output = features / (clip + ".npz")
                if not output.exists():
                    row = measure(clip)
                    save_npz(output, **captured, audio_status=row["audio_status"],
                             deployment_scores=[row[key] if row[key] is not None else np.nan
                                                for key in ("visual_probability", "audio_probability",
                                                            "either_probability")],
                             **{f"ms_{key}": row[key] for key in
                                ("ingest", "decode", "preprocess", "encoder", "scoring", "total")})
                if i % 25 == 0:
                    print(f"{i}/{len(ids['all'])} reference clips", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--launch-epoch", type=float, default=float(os.getenv("SLOP_LAUNCH_EPOCH", 0)))
    run(parser.parse_args())
