import csv
import json

import numpy as np
from threadpoolctl import threadpool_limits

from experiment.embed_pe_av import REVISION
from experiment.evaluate_pe_av import SEED, feature_tables, grouped_splits, summarize, tune_probe
from experiment.inspect_dataset import RESULTS, read_rows


REVIEW_TARGET = .25


def thresholds(margins):
    return [float(np.quantile(np.abs(margins[(margins >= 0) == label]), REVIEW_TARGET)) for label in (0, 1)]


def accept(margins, bounds):
    return np.abs(margins) >= np.asarray(bounds)[(margins >= 0).astype(int)]


def measure(y, margins, accepted):
    return {
        "coverage": float(np.mean(accepted)),
        "human_coverage": float(np.mean(accepted[y == 0])),
        "ai_coverage": float(np.mean(accepted[y == 1])),
        "accepted": summarize(y[accepted], margins[accepted]),
        "all": summarize(y, margins),
    }


def bootstrap_gain(y, groups, margins, accepted):
    rng = np.random.default_rng(SEED)
    by_group = [np.flatnonzero(groups == name) for name in np.unique(groups)]
    gains = []
    for sample in rng.integers(len(by_group), size=(2500, len(by_group))):
        indices = np.concatenate([by_group[index] for index in sample])
        subset = indices[accepted[indices]]
        if np.unique(y[subset]).size < 2:
            continue
        def bacc(index):
            label = y[index]
            return .5 * (np.mean(margins[index][label == 1] >= 0) + np.mean(margins[index][label == 0] < 0))
        gains.append(bacc(subset) - bacc(indices))
    return np.quantile(gains, [.025, .975]).tolist()


def main():
    rows = [row for row in read_rows() if row["video"] in {"ai", "human"}]
    with (RESULTS / "held_out_predictions.csv").open(newline="", encoding="utf-8") as file:
        previous = {row["id"]: row for row in csv.DictReader(file)}
    y = np.array([row["video"] == "ai" for row in rows], dtype=int)
    styles = np.array([row["type"] for row in rows])
    groups = np.array([previous[row["id"]]["group"] for row in rows])
    fold_ids = np.array([int(previous[row["id"]]["outer_fold"]) for row in rows])
    margins = np.array([float(previous[row["id"]]["probe_video"]) for row in rows])
    features, _ = feature_tables(rows)
    x = features["probe_video"]
    accepted = np.zeros(len(rows), dtype=bool)
    by_fold = {}
    for fold in sorted(set(fold_ids)):
        train, test = fold_ids != fold, fold_ids == fold
        inside = grouped_splits(y[train], styles[train], groups[train], 4, SEED + int(fold))
        _, training_margins = tune_probe(x[train], y[train], inside)
        bounds = thresholds(training_margins)
        accepted[test] = accept(margins[test], bounds)
        by_fold[str(fold)] = bounds
    final_splits = grouped_splits(y, styles, groups, 4, SEED + 99)
    _, final_margins = tune_probe(x, y, final_splits)
    final_bounds = thresholds(final_margins)
    with (RESULTS / "v2_external_predictions.csv").open(newline="", encoding="utf-8") as file:
        external = list(csv.DictReader(file))
    external_y = np.array([int(row["label"]) for row in external])
    external_margins = np.array([float(row["v1_video"]) for row in external])
    report = {
        "checkpoint_revision": REVISION,
        "probe": "probe_video",
        "shorts": measure(y, margins, accepted),
        "shorts_balanced_accuracy_gain_95_percent": bootstrap_gain(y, groups, margins, accepted),
        "external": measure(external_y, external_margins, accept(external_margins, final_bounds)),
        "fold_bounds_human_ai": by_fold,
        "deployment_bounds_human_ai": final_bounds,
        "review_target": REVIEW_TARGET,
    }
    (RESULTS / "v2_triage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
