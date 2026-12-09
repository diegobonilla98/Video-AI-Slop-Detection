"""Offline inference for the compressed detector."""
import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
from scipy.signal import resample_poly
from scipy.special import expit
import torch

if __package__:
    from experiment.media_windows import decode_windows
else:
    from media_windows import decode_windows

SILENCE_PEAK = 1e-4


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def prepare_images(frames, cfg):
    pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255)
    size = int(cfg["image_size"])
    pixels = torch.nn.functional.interpolate(pixels, (size, size), mode="bilinear",
                                             align_corners=False, antialias=True)
    mean = torch.tensor(cfg["image_mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["image_std"]).view(1, 3, 1, 1)
    return ((pixels - mean) / std).contiguous().numpy()


def prepare_audio(windows, mel):
    waveforms = np.zeros((len(windows), 96000), dtype=np.float32)
    for i, (_, wave) in enumerate(windows):
        if wave is not None and wave.size:
            values = resample_poly(wave, 2, 3)[:96000]
            waveforms[i, :len(values)] = values
    return mel(torch.from_numpy(waveforms)).float().contiguous().numpy()


def audio_status(windows):
    if all(wave is None for _, wave in windows):
        return "no_track"
    if any(wave is not None and wave.size and np.max(np.abs(wave)) >= SILENCE_PEAK for _, wave in windows):
        return "scored"
    return "silent_excerpts"


class Branch:
    def __init__(self, path, device, threads):
        self.device = device
        if path.suffix == ".onnx":
            import onnxruntime as ort

            if device != "cpu":
                raise ValueError("This ONNX artifact uses ONNX Runtime CPUExecutionProvider")
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            self.input = self.session.get_inputs()[0].name
            self.module = None
        else:
            self.module = torch.jit.load(str(path), map_location=device).eval()

    def __call__(self, array):
        if self.module is None:
            return self.session.run(None, {self.input: array})[0]
        return self.module(torch.from_numpy(array).to(self.device)).float().cpu().numpy()


class Detector:
    def __init__(self, folder, device="cpu", threads=4):
        folder = Path(folder)
        self.config = json.loads((folder / "model.json").read_text())
        self.vision = Branch(folder / self.config["visual_file"], device, threads)
        self.audio = Branch(folder / self.config["audio_file"], device, threads)
        self.mel = torch.jit.load(str(folder / "mel.pt"), map_location="cpu").eval()
        self.device = device
        for key in ("audio_head", "visual_head"):
            head = self.config[key]
            if "embedding" in head:
                for field in ("weights", "intercept", "probe"):
                    head["embedding"][field] = np.asarray(head["embedding"][field], dtype=np.float32)

    @staticmethod
    def margins(features, head):
        values = ((features - head["offset"]) / head["scale"]).clip(-20, 20)
        result = values @ np.asarray(head["weights"]) + head["bias"]
        if "embedding" in head:
            weights = head["embedding"]
            projection = unit(values @ weights["weights"].T + weights["intercept"])
            result += projection @ weights["probe"] + weights["bias"]
        return result

    def scores(self, visual, audio=None):
        config = self.config
        vm = self.margins(visual, config["visual_head"])
        if audio is None:
            bias, weight = config["visual_calibration"]
            visual = expit(bias + weight * vm)
            return np.column_stack((visual, np.zeros_like(visual), visual))
        am = self.margins(audio, config["audio_head"])
        bias, weight = np.asarray(config["calibration"]).T
        visual, audio = expit(bias + weight * np.column_stack((vm, am))).T
        independent = visual * audio
        lower = np.maximum(0, visual + audio - 1)
        upper = np.minimum(visual, audio)
        dependence = config["dependence"]
        both = independent + dependence * (upper - independent if dependence >= 0 else independent - lower)
        return np.column_stack((visual, audio, (visual + audio - both).clip(0, 1)))

    def decode(self, path, video_threads):
        return decode_windows(path, allow_missing_audio=True, with_timing=True, frame_size=224,
                              video_threads=video_threads, video_thread_type="FRAME",
                              frame_positions=self.config["frame_positions"],
                              parallel_audio=self.config.get("parallel_audio", False),
                              seek_to_first_frame=self.config.get("seek_to_first_frame", False))

    @torch.inference_mode()
    def features(self, windows):
        status = audio_status(windows)
        pre = time.perf_counter()
        frames = np.concatenate([pixels for pixels, _ in windows])
        images = prepare_images(frames, self.config)
        mel = prepare_audio(windows, self.mel) if status == "scored" else None
        encode = time.perf_counter()
        feats = self.vision(images)
        visual = unit(feats.reshape(len(windows), len(windows[0][0]), -1).mean(axis=1))
        audio = unit(self.audio(mel)) if mel is not None else None
        end = time.perf_counter()
        return visual, audio, status, (encode - pre) * 1000, (end - encode) * 1000

    def analyze(self, path, evidence=False, video_threads=4, timings=False):
        start = time.perf_counter()
        path = Path(path)
        path.stat()
        opened = time.perf_counter()
        windows, timestamps = self.decode(path, video_threads)
        decoded = time.perf_counter()
        visual, audio, status, preprocessing, encoder = self.features(windows)
        at_scoring = time.perf_counter()
        scores = self.scores(unit(visual.mean(axis=0, keepdims=True)),
                             unit(audio.mean(axis=0, keepdims=True)) if audio is not None else None)[0]
        threshold = self.config["flag_threshold"]
        result = {"visual_probability": float(scores[0]),
                  "audio_probability": float(scores[1]) if status != "silent_excerpts" else None,
                  "either_probability": float(scores[2]), "flag_threshold": threshold,
                  "flagged": bool(scores[2] >= threshold), "audio_status": status}
        if evidence:
            solo = self.scores(unit(visual), unit(audio) if audio is not None else None)
            result["excerpt_evidence"] = [
                {"start": left, "end": right, "frame": pixels[len(pixels)//2],
                 "deltas": {key: float(diff) for key, diff in
                            zip(("Visuals", "Audio", "Overall"), scores - other)}}
                for (pixels, _), (left, right), other in zip(windows, timestamps, reversed(solo))]
        end = time.perf_counter()
        if timings:
            result["ms"] = {"ingest": (opened - start) * 1000, "decode": (decoded - opened) * 1000,
                            "preprocess": preprocessing, "encoder": encoder,
                            "scoring": (end - at_scoring) * 1000, "total": (end - start) * 1000}
        return result


def configure_threads(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def benchmark(detector, paths, output, load_ms, cold_device, threads, video_threads, folder):
    import resource

    rows = []
    for path in [paths[0], *paths]:
        result = detector.analyze(path, evidence=True, timings=True, video_threads=video_threads)
        rows.append({"id": path.stem, **result.pop("ms"),
                     **{key: v for key, v in result.items() if key != "excerpt_evidence"}})
        if len(rows) == 1:
            cold = ((time.time() - cold_device) * 1000 if cold_device
                    else load_ms + rows[0]["total"])
    artifact_bytes = sum(p.stat().st_size for p in Path(folder).iterdir() if p.is_file())
    metadata = {
        "clip_count": len(paths), "threads": threads, "video_threads": video_threads,
        "device": detector.device, "artifact_bytes": artifact_bytes, "batch_size_clips": 1,
        "runtime": detector.config["runtime"], "host": platform.node(), "platform": platform.platform(),
        "versions": {p: version(p) for p in ("torch", "av", "numpy", "scipy", "imageio-ffmpeg",
              *(("onnxruntime",) if detector.config["runtime"] in ("onnx", "int8") else ()))},
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "parallel_audio": detector.config.get("parallel_audio", False),
        "seek_to_first_frame": detector.config.get("seek_to_first_frame", False),
        "load_ms": load_ms, "process_start_to_first_result_ms": cold,
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if detector.device == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if detector.device == "cuda" else None,
        "warm_ms": {key: dict(zip(("p50", "p95"), np.percentile([r[key] for r in rows[1:]], [50, 95])))
                    for key in ("ingest", "decode", "preprocess", "encoder", "scoring", "total")},
    }
    output.mkdir(exist_ok=True, parents=True)
    (output / "benchmark.json").write_text(json.dumps(metadata, indent=2))
    with (output / "timings.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="*", type=Path)
    parser.add_argument("--artifact", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--video-threads", type=int, default=4)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--shorts", type=Path)
    parser.add_argument("--evidence", type=Path, help="Directory for PNG evidence thumbnails")
    args = parser.parse_args()
    configure_threads(args.threads)
    start = time.perf_counter()
    detector = Detector(args.artifact, args.device, args.threads)
    if args.device == "cuda":
        torch.cuda.synchronize()
    load = (time.perf_counter() - start) * 1000
    if args.benchmark:
        ids = json.loads(args.manifest.read_text())["sample"]
        paths = [args.shorts / (clip + ".mp4") for clip in ids]
        benchmark(detector, paths, args.benchmark, load, float(os.getenv("SLOP_LAUNCH_EPOCH", 0)),
                  args.threads, args.video_threads, args.artifact)
        return
    if not args.videos:
        parser.error("Provide one or more local video paths")
    if args.evidence:
        args.evidence.mkdir(exist_ok=True, parents=True)
    for video in args.videos:
        result = detector.analyze(video, evidence=bool(args.evidence), video_threads=args.video_threads)
        for index, excerpt in enumerate(result.get("excerpt_evidence", []), 1):
            from PIL import Image

            path = args.evidence / f"{video.stem}-{index}.png"
            Image.fromarray(excerpt.pop("frame")).save(path)
            excerpt["frame"] = str(path)
        print(json.dumps({"video": str(video), **result}, indent=2))


if __name__ == "__main__":
    main()
