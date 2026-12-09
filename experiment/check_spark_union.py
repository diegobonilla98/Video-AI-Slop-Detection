"""Combine independent labeled external modalities in a controlled four-class check."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment.evaluate_spark import metric
from experiment.train_slop_probabilities import MODEL_PATH


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def probability(visual, audio, dependence):
    independent = visual * audio
    lower = max(0., visual + audio - 1)
    upper = min(visual, audio)
    both = independent + dependence * (upper - independent if dependence >= 0 else independent - lower)
    return float(np.clip(visual + audio - both, 0, 1))


def run(args):
    teacher = json.loads(MODEL_PATH.read_text())
    model = json.loads(args.artifact.read_text())
    visual = read(args.visual)
    audio = read(args.audio)
    order = lambda record: hashlib.sha256(record["clip"].encode()).hexdigest()
    a_pos = iter(sorted([r for r in audio if r["label"] == "1"], key=order))
    a_neg = iter(sorted([r for r in audio if r["label"] == "0"], key=order))
    pairs = []
    for label in ("0", "1"):
        rows = sorted([r for r in visual if r["label"] == label], key=order)
        for i, v in enumerate(rows):
            a = next(a_pos if i % 2 else a_neg)
            t = probability(float(v["teacher_audible"]), float(a["teacher"]), teacher["dependence"])
            c = probability(float(v["candidate_audible"]), float(a["student"]), model["dependence"])
            pairs.append((v["clip"], a["clip"], int(v["label"]), int(a["label"]),
                          int(v["label"] == "1" or a["label"] == "1"), t, c))
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("visual_clip", "audio_clip", "visual_label", "audio_label", "union_label",
                         "teacher", "candidate"))
        writer.writerows(pairs)
    y = np.array([r[4] for r in pairs])
    result = {"method": "Independent external visual and audio excerpts paired by label into 25 of each combination.",
              "scope": "A controlled score-fusion test using independently sourced modalities. Each pair is constructed from two different source clips.",
              "teacher": metric(y, np.array([r[5] for r in pairs]), teacher["flag_threshold"]),
              "candidate": metric(y, np.array([r[6] for r in pairs]), model["flag_threshold"]),
              "teacher_threshold": teacher["flag_threshold"], "candidate_threshold": model["flag_threshold"]}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
