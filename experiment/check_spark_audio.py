"""Measure audio-only generalization on a held-out, speaker-balanced In-the-Wild slice."""
import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from experiment.embed_spark_pe import load
from experiment.embed_spark_students import RESEARCH
from experiment.evaluate_spark import branch_margin, metric, pool
from experiment.spark_artifact import Detector, prepare_audio, unit
from experiment.train_slop_probabilities import MODEL_PATH

DATA = RESEARCH / "external_audio"


def examples(root, per_speaker, requested_ids=None):
    choices = defaultdict(lambda: {0: [], 1: []})
    for path in sorted((root / "data").glob("*.parquet")):
        table = pq.read_table(path, columns=["label", "notes"])
        for index, row in enumerate(table.to_pylist()):
            notes = json.loads(row["notes"])
            name, clip = notes["speaker"], notes["utterance_id"]
            digest = hashlib.sha256(clip.encode()).hexdigest()
            if requested_ids is None or clip in requested_ids:
                choices[name][row["label"]].append((digest, path, index, clip))
    requested = defaultdict(list)
    for name, classes in sorted(choices.items()):
        if any(len(values) < per_speaker for values in classes.values()):
            continue
        for label, values in classes.items():
            for _, path, index, clip in sorted(values)[:per_speaker * 3]:
                requested[path].append((index, clip, name, label))
    rows = []
    for path, values in requested.items():
        audio = pq.read_table(path, columns=["audio"])["audio"]
        for index, clip, speaker, label in values:
            waveform, sr = sf.read(io.BytesIO(audio[index].as_py()["bytes"]), dtype="float32")
            if sr != 16000:
                raise ValueError(f"Unexpected {sr} Hz sample rate for {clip}")
            if waveform.ndim != 1 or len(waveform) < 16000:
                continue
            waveform = resample_poly(waveform, 3, 1)
            duration = len(waveform)
            length = min(duration, 3 * 48000)
            start = [min(max(0, int(duration * pos - length / 2)), duration - length) for pos in (.25, .75)]
            windows = [(None, waveform[offset:offset+length]) for offset in start]
            rows.append((clip, speaker, label, windows))
    return balanced(rows, per_speaker)


def balanced(rows, per_speaker):
    choices = defaultdict(lambda: {0: [], 1: []})
    for row in rows:
        choices[row[1]][row[2]].append(row)
    cohorts = []
    for _, values in sorted(choices.items()):
        n = min(per_speaker, len(values[0]), len(values[1]))
        for label in (0, 1):
            cohorts.extend(sorted(values[label], key=lambda row: hashlib.sha256(row[0].encode()).hexdigest())[:n])
    return cohorts


@torch.inference_mode()
def run(args):
    cached_teacher = {}
    if args.teacher_predictions:
        with args.teacher_predictions.open(newline="") as file:
            cached_teacher = {row["clip"]: float(row["teacher"]) for row in csv.DictReader(file)}
    else:
        teacher_model, processor = load("pe-large", "cuda", torch.bfloat16)
    teacher_probe = json.loads(MODEL_PATH.read_text())
    weights, bias = teacher_probe["probes"][1]["weights"], teacher_probe["probes"][1]["intercept"]
    offset, slope = teacher_probe["calibration"][1]
    detector = Detector(args.artifact, args.device, args.threads)
    rows = []
    for clip, speaker, label, windows in examples(args.data, args.per_speaker, set(cached_teacher) or None):
        if cached_teacher:
            teacher_score = cached_teacher[clip]
        else:
            streams = []
            for _, wave in windows:
                values = processor.feature_extractor(wave, sampling_rate=48000, return_tensors="pt").to("cuda")
                encoded = teacher_model.audio_video_encoder.embedder.audio_encoder(
                    values["input_values"].to(torch.bfloat16), padding_mask=values.get("padding_mask"))
                embedding = teacher_model.audio_model.audio_head(encoded.pooler_output).float().cpu().numpy()
                streams.append(unit(embedding)[0])
            teacher_score = expit(offset + slope * (pool(np.stack(streams)) @ weights + bias))
        audio = unit(detector.audio(prepare_audio(windows, detector.mel)))
        cfg = detector.config
        audio_margin = branch_margin(unit(audio.mean(axis=0, keepdims=True)), cfg["audio_head"])[0]
        offset_s, slope_s = cfg["calibration"][1]
        rows.append((clip, speaker, label, float(teacher_score), float(expit(offset_s + slope_s * audio_margin))))
    if cached_teacher:
        assert {row[0] for row in rows} == set(cached_teacher)
    summarize(args, rows)


def summarize(args, rows):
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("clip", "speaker", "label", "teacher", "student"))
        writer.writerows(rows)
    labels = np.array([r[2] for r in rows])
    teacher = np.array([r[3] for r in rows])
    student = np.array([r[4] for r in rows])
    speakers = np.array([r[1] for r in rows])
    groups = [np.flatnonzero(speakers == name) for name in sorted(set(speakers))]
    rng = np.random.default_rng(42)
    deltas = []
    for sample in rng.integers(len(groups), size=(1000, len(groups))):
        indices = np.concatenate([groups[index] for index in sample])
        deltas.append(roc_auc_score(labels[indices], student[indices]) -
                      roc_auc_score(labels[indices], teacher[indices]))
    summary = {"dataset": (args.data / "source.txt").read_text().strip(), "speaker_count": len(groups),
               "teacher": metric(labels, teacher, .5), "student": metric(labels, student, .5),
               "paired_speaker_bootstrap_auc_ci95": np.percentile(deltas, [2.5, 97.5]).tolist(),
               "note": "Audio-only transfer with the calibrated audio head. Scores do not estimate the video union."}
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--from-predictions", type=Path)
    parser.add_argument("--teacher-predictions", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--per-speaker", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.from_predictions:
        with args.from_predictions.open(newline="") as file:
            rows = [(r["clip"], r["speaker"], int(r["label"]), float(r["teacher"]), float(r["student"]))
                    for r in csv.DictReader(file)]
        summarize(args, balanced(rows, args.per_speaker))
    else:
        if not args.artifact:
            parser.error("--artifact is required for inference")
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        run(args)
