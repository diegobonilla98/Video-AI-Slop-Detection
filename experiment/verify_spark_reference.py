"""Validate the saved reference folds and numerical equivalence of the PE-AV split."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiment.embed_spark_students import RESEARCH
from experiment.evaluate_spark import LOCKED, dataset, read_branch, summarize
from experiment.evaluate_pe_av import SEED
from experiment.train_slop_probabilities import MODEL_PATH, predict, read_embeddings, train


def compare(first, second, thresholds):
    error = np.abs(first - second)
    return {"max": np.nanmax(error, axis=0).tolist(), "p95": np.nanpercentile(error, 95, axis=0).tolist(),
            "flag_changes": int(((first[:, 2] >= thresholds) != (second[:, 2] >= thresholds)).sum())}


def read_timed(directory):
    with (directory / "timings.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))[1:]
    return {r["id"]: [float(r[k]) if r[k] else np.nan
                     for k in ("visual_probability", "audio_probability", "either_probability")] for r in rows}


def verify(output):
    rows, labels, groups, folds, styles, historical, historical_thresholds = dataset()
    features = read_embeddings(rows)
    live_root = RESEARCH / "reference_bf16" / "features"
    live_audio, silent = read_branch(live_root, "audio", rows, status=True)
    live = [read_branch(live_root, "video", rows)[0], live_audio]
    cfg = json.loads(MODEL_PATH.read_text())
    for corpus in (features, live):
        assert len(corpus[0]) == len(rows)
    result = {"deployed_threshold": cfg["flag_threshold"], "runtime_silent_clips": int(silent.sum())}
    for name, dataset_features in (("saved_windows_cache", features), ("spark_bf16", live)):
        scores = np.empty((len(rows), 3))
        thresholds = np.empty(len(rows))
        for fold in np.unique(folds):
            fitting = np.flatnonzero(folds != fold)
            held = np.flatnonzero(folds == fold)
            fitted = train(dataset_features, labels[:, :2], groups, fitting, silent, SEED + int(fold))
            scores[held], _ = predict([x[held] for x in dataset_features], fitted, silent[held])
            thresholds[held] = fitted["flag_threshold"]
        result[name] = {"metrics": summarize(labels, scores, thresholds),
                        "locked_metrics": summarize(labels, scores, LOCKED),
                        "vs_historical_at_locked_threshold": compare(scores, historical, LOCKED)}
        with (output / (name + "_predictions.csv")).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("id", "group", "fold", "style", "visual_label", "audio_label", "union_label",
                             "visual", "audio", "either", "fold_threshold", "flagged"))
            writer.writerows(zip([r["id"] for r in rows], groups, folds, styles, *labels.T, *scores.T, thresholds,
                                 scores[:, 2] >= thresholds))
    path = RESEARCH / "pe" / "pe-large-split8"
    visual, split_silent = read_branch(path, "video", rows, status=True)
    audio, _ = read_branch(path, "audio", rows)
    assert (silent == split_silent).all()
    scores, _ = predict([visual, audio], cfg, silent)
    deployed = np.stack([np.load(live_root / (r["id"] + ".npz"))["deployment_scores"] for r in rows])
    result["skip_joint_parity_all_clips"] = compare(scores, deployed, LOCKED)
    feature_errors = {"video": [], "audio": []}
    for row in rows:
        filename = row["id"] + ".npz"
        with np.load(live_root / filename) as reference, np.load(path / filename) as split:
            for field in feature_errors:
                if field in reference:
                    feature_errors[field].append(float(np.max(np.abs(reference[field] - split[field]))))
    result["skip_joint_embeddings_max_abs_diff"] = {key: max(value) for key, value in feature_errors.items()}
    fp32 = read_timed(RESEARCH / "reference_fp32")
    bf16 = read_timed(RESEARCH / "reference_bf16")
    result["fp32_vs_bf16_fixed_30_clip_sample"] = compare(np.array(list(fp32.values())),
                                                        np.array([bf16[key] for key in fp32]), LOCKED)
    (output / "reproduction.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESEARCH / "reproduction")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=2):
        verify(args.output)
