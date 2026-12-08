import csv
import json
from collections import Counter
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from experiment.embed_external_aigvdet import EXTERNAL_FEATURES
from experiment.embed_pe_av import FEATURE_DIR, REVISION
from experiment.evaluate_pe_av import SEED, STYLES, build_groups, grouped_splits, summarize, unit
from experiment.inspect_dataset import RESULTS, read_rows
from experiment.visual_cues import CUES_DIR


METHODS = ("creator_weighted", "style_invariant", "window_kernel", "forensic_cues", "visual_hybrid")
STRENGTHS = (.1, 1, 10, 100)
EXTERNAL_REPOSITORY = "xmulz/AIGVDet"
EXTERNAL_REVISION = "c1326befed8ea265e547984e1e25fe83e6b2a7bf"
ORIGINAL = "v1_video"
SELECTED = "nested_selection"
BUNDLE = RESULTS / "v2_candidate.joblib"


@dataclass
class Features:
    windows: np.ndarray
    cues: np.ndarray

    @property
    def video(self):
        return unit(self.windows.mean(axis=1))

    def take(self, indices):
        return Features(self.windows[indices], self.cues[indices])


def class_creator_weights(y, styles, groups, style_balance):
    strata = styles if style_balance else np.full(len(y), "")
    keys = list(zip(strata, y, groups))
    sizes = Counter(keys)
    channels = Counter((style, label) for style, label, _ in sizes)
    weights = np.array([1 / (sizes[key] * channels[key[:2]]) for key in keys])
    return weights / weights.mean()


def distribution_kernel(left, right):
    dot = np.einsum("ifd,jgd->ifjg", left, right, optimize=True)
    return np.exp(1.5 * (dot - 1)).mean(axis=(1, 3))


class Candidate:
    def __init__(self, method, strength):
        self.method = method
        self.strength = strength
        self.basis = None
        self.scaler = None
        self.memory = None

    def design(self, x):
        if self.method == "window_kernel":
            return distribution_kernel(x.windows, self.memory)
        video = x.video
        if self.basis is not None:
            video = video - (video @ self.basis.T) @ self.basis
        if self.scaler is None:
            return video
        cues = np.clip(self.scaler.transform(x.cues), -4, 4) / np.sqrt(x.cues.shape[1])
        if self.method == "forensic_cues":
            return cues
        return np.concatenate((video, .6 * cues), axis=1)

    def fit(self, x, y, styles, groups):
        weights = class_creator_weights(y, styles, groups, self.method != "creator_weighted")
        if self.method == "style_invariant":
            video = x.video
            means = np.stack([
                np.average(video[styles == value], weights=weights[styles == value], axis=0)
                for value in np.unique(styles)
            ])
            _, _, directions = np.linalg.svd(means - means.mean(axis=0), full_matrices=False)
            self.basis = directions[:len(means) - 1]
        if self.method in {"forensic_cues", "visual_hybrid"}:
            self.scaler = StandardScaler().fit(x.cues, sample_weight=weights)
        if self.method == "window_kernel":
            self.memory = x.windows
            self.estimator = SVC(kernel="precomputed", C=self.strength)
        else:
            self.estimator = LogisticRegression(C=self.strength, max_iter=1000)
        design = self.design(x)
        self.estimator.fit(design, y, sample_weight=weights)
        self.scale = max(np.std(self.estimator.decision_function(design)), .01)
        return self

    def score(self, x):
        return self.estimator.decision_function(self.design(x)) / self.scale


def robust_accuracy(y, styles, prediction):
    eligible = [
        styles == style for style in np.unique(styles)
        if len(np.unique(y[styles == style])) == 2
    ]
    ordinary = balanced_accuracy_score(y, prediction)
    within_style = [balanced_accuracy_score(y[mask], prediction[mask]) for mask in eligible]
    return .5 * ordinary + .5 * np.mean(within_style)


def train_grid(x, y, styles, groups, splits):
    selected = {}
    for method in METHODS:
        best = None
        for strength in STRENGTHS:
            scores = np.empty(len(y))
            for train, test in splits:
                model = Candidate(method, strength).fit(x.take(train), y[train], styles[train], groups[train])
                scores[test] = model.score(x.take(test))
            thresholds = np.r_[0, np.linspace(-.75, .75, 13)]
            threshold = max(thresholds, key=lambda value: (
                robust_accuracy(y, styles, scores >= value), -abs(value),
            ))
            objective = robust_accuracy(y, styles, scores >= threshold)
            if best is None or objective > best["objective"]:
                best = {"C": strength, "threshold": float(threshold), "objective": float(objective)}
        selected[method] = best
    return selected


def train_and_score(x, y, styles, groups, validation, splits):
    configurations = train_grid(x, y, styles, groups, splits)
    scores = {}
    for method, setup in configurations.items():
        fit = Candidate(method, setup["C"]).fit(x, y, styles, groups)
        scores[method] = fit.score(validation) - setup["threshold"]
    winner = max(configurations, key=lambda name: configurations[name]["objective"])
    scores[SELECTED] = scores[winner]
    return scores, winner, configurations


def bootstrap_delta(y, groups, baseline, prediction):
    rng = np.random.default_rng(SEED)
    by_group = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    changes = []
    for sample in rng.integers(0, len(by_group), size=(3000, len(by_group))):
        indices = np.concatenate([by_group[index] for index in sample])
        labels = y[indices]
        if np.unique(labels).size == 2:
            new = balanced_accuracy_score(labels, prediction[indices] >= 0)
            old = balanced_accuracy_score(labels, baseline[indices] >= 0)
            changes.append(new - old)
    return np.quantile(changes, [.025, .975]).tolist()


def read_features(rows):
    video, cues = [], []
    for row in rows:
        filename = row["id"] + ".npz"
        with np.load(FEATURE_DIR / filename) as peav, np.load(CUES_DIR / filename) as artifacts:
            video.append(peav["video"])
            cues.append(artifacts["cues"])
    return Features(np.stack(video), np.stack(cues))


def external_test(bundle):
    entries = []
    for path in sorted(EXTERNAL_FEATURES.glob("*.npz")):
        with np.load(path) as arrays:
            entries.append((path.stem, int(arrays["label"]), arrays["video"], arrays["cues"]))
    ids, labels, windows, cues = zip(*entries)
    if Counter(labels) != {0: 50, 1: 50}:
        raise ValueError("Incomplete external benchmark")
    x = Features(np.stack(windows), np.stack(cues))
    y = np.array(labels)
    with (RESULTS / "linear_probes.json").open(encoding="utf-8") as file:
        weights = json.load(file)["models"]["probe_video"]
    scores = {
        ORIGINAL: x.video @ np.array(weights["weights"]) + weights["intercept"],
        SELECTED: bundle["estimator"].score(x) - bundle["configuration"]["threshold"],
    }
    summary = {method: summarize(y, value) for method, value in scores.items()}
    with (RESULTS / "v2_external_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["clip", "label", *scores])
        writer.writerows(zip(ids, labels, *scores.values()))
    return summary


def main():
    rows = [row for row in read_rows() if row["video"] in {"ai", "human"}]
    y = np.array([row["video"] == "ai" for row in rows], dtype=int)
    styles = np.array([row["type"] for row in rows])
    with (RESULTS / "metadata.json").open(encoding="utf-8") as file:
        group_map, _ = build_groups(json.load(file))
    groups = np.array([group_map[row["id"]] for row in rows])
    with (RESULTS / "held_out_predictions.csv").open(newline="", encoding="utf-8") as file:
        previous = {row["id"]: row for row in csv.DictReader(file)}
    fold_id = np.array([int(previous[row["id"]]["outer_fold"]) for row in rows])
    folds = [(np.flatnonzero(fold_id != fold), np.flatnonzero(fold_id == fold)) for fold in sorted(set(fold_id))]
    if any(set(groups[train]) & set(groups[test]) for train, test in folds):
        raise ValueError("A creator is in both training and evaluation")
    x = read_features(rows)
    scores = {name: np.empty(len(rows)) for name in (*METHODS, SELECTED)}
    scores[ORIGINAL] = np.array([float(previous[row["id"]]["probe_video"]) for row in rows])
    details = []
    for fold, (train, test) in enumerate(folds, start=1):
        inside = grouped_splits(y[train], styles[train], groups[train], 4, SEED + fold)
        validation, winner, configurations = train_and_score(
            x.take(train), y[train], styles[train], groups[train], x.take(test), inside,
        )
        for name, value in validation.items():
            scores[name][test] = value
        details.append({"fold": fold, "winner": winner, "configurations": configurations})
        print(f"Finished outer fold {fold}; selected {winner}", flush=True)

    for name, values in scores.items():
        metrics = summarize(y, values)
        print(f"{name}: balanced accuracy {metrics['balanced_accuracy']:.3f}, AUC {metrics['roc_auc']:.3f}", flush=True)
    final_splits = grouped_splits(y, styles, groups, 4, SEED + 99)
    configurations = train_grid(x, y, styles, groups, final_splits)
    final_method = max(configurations, key=lambda name: configurations[name]["objective"])
    setup = configurations[final_method]
    estimator = Candidate(final_method, setup["C"]).fit(x, y, styles, groups)
    bundle = {"method": final_method, "estimator": estimator, "configuration": setup, "checkpoint_revision": REVISION}
    joblib.dump(dict(bundle, estimator=vars(estimator)), BUNDLE)
    print(f"Frozen deployment candidate: {final_method}", flush=True)

    transfer = {}
    with (RESULTS / "evaluation.json").open(encoding="utf-8") as file:
        old_transfer = json.load(file)["leave_one_style_out"]
    for style in STYLES:
        test = styles == style
        train = (~test) & ~np.isin(groups, groups[test])
        strata = styles[train]
        if min(Counter(zip(strata, y[train])).values()) < 3:
            strata = np.full(np.sum(train), "all")
        splits = grouped_splits(y[train], strata, groups[train], 3, SEED + 100)
        margins, winner, _ = train_and_score(x.take(train), y[train], styles[train], groups[train], x.take(test), splits)
        transfer[style] = {
            "selected": winner, ORIGINAL: old_transfer[style]["probe_video"],
            SELECTED: summarize(y[test], margins[SELECTED]),
        }
    metrics = {name: summarize(y, value) for name, value in scores.items()}
    delta = bootstrap_delta(y, groups, scores[ORIGINAL], scores[SELECTED])
    report = {
        "metrics": metrics,
        "nested_selection_minus_v1_balanced_accuracy_95_percent": delta,
        "by_style": {
            style: {name: summarize(y[styles == style], value[styles == style]) for name, value in scores.items()}
            for style in STYLES
        },
        "leave_one_style_out": transfer,
        "folds": details,
        "final_candidate_frozen_before_external_evaluation": {"method": final_method, **setup},
        "external": {"repository": EXTERNAL_REPOSITORY, "revision": EXTERNAL_REVISION,
                     "metrics": external_test(bundle)},
    }
    (RESULTS / "v2_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (RESULTS / "v2_held_out_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "label", "style", "group", "outer_fold", *scores])
        writer.writerows(zip([row["id"] for row in rows], y, styles, groups, fold_id, *scores.values()))
    print(json.dumps({key: report[key] for key in (
        "nested_selection_minus_v1_balanced_accuracy_95_percent", "external",
    )}, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
