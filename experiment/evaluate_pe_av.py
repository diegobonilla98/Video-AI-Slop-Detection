import csv
import hashlib
import json
from collections import Counter
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from experiment.embed_pe_av import (
    CHECKPOINT, FEATURE_DIR, FRAMES_PER_WINDOW, PROMPTS, REVISION, TEXT_FEATURES,
    WINDOW_CENTERS, WINDOW_SECONDS,
)
from experiment.inspect_dataset import DATASET, RESULTS, read_rows


SEED = 311
REGULARIZATION = (.01, .1, 1, 10, 100)
MODALITIES = ("video", "joint", "audio")
STYLES = ("2d animation", "3d animation", "realistic")
PRIMARY = "probe_video"


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def duplicate_hashes(hashes):
    distinct = []
    for value in hashes:
        if all((value ^ previous).bit_count() > 5 for previous in distinct):
            distinct.append(value)
    return distinct


def frames_match(first, second):
    if len(first) < 3 or len(second) < 3:
        return False
    matches = [[j for j, right in enumerate(second) if (left ^ right).bit_count() <= 6] for left in first]
    matched = set()
    for candidates in sorted(matches, key=len):
        for candidate in candidates:
            if candidate not in matched:
                matched.add(candidate)
                break
        if len(matched) >= 3:
            return True
    return False


def build_groups(records):
    parents = {record["id"]: record["id"] for record in records}

    def find(item):
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    def join(first, second):
        left, right = sorted((find(first), find(second)))
        parents[right] = left

    creators = {}
    for record in records:
        creator, video_id = record["creator"], record["id"]
        if creator:
            join(video_id, creators.setdefault(creator, video_id))
    distinct = {record["id"]: duplicate_hashes(record["hashes"]) for record in records}
    pairs = []
    for first, second in combinations(records, 2):
        left, right = first["id"], second["id"]
        if frames_match(distinct[left], distinct[right]):
            pairs.append((left, right))
            join(left, right)
    return {video_id: find(video_id) for video_id in parents}, pairs


def grouped_splits(y, styles, groups, folds, seed):
    stratification = np.array([f"{style}/{label}" for style, label in zip(styles, y)])
    _, strata = np.unique(stratification, return_inverse=True)
    target_strata = np.bincount(strata) / folds
    target_classes = np.bincount(y) / folds
    best = None
    best_cost = np.inf
    for candidate in range(seed, seed + 24):
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=candidate)
        splits = list(splitter.split(y, stratification, groups))
        if any(len(set(y[test])) < 2 or len(set(y[train])) < 2 for train, test in splits):
            continue
        cost = sum(
            np.sum((np.bincount(y[test], minlength=2) - target_classes) ** 2 / target_classes)
            + np.sum((np.bincount(strata[test], minlength=len(target_strata)) - target_strata) ** 2 / target_strata)
            for _, test in splits
        )
        if cost < best_cost:
            best, best_cost = splits, cost
    if best is None or any(set(groups[train]) & set(groups[test]) for train, test in best):
        raise ValueError("Invalid grouped folds")
    return best


def fit_probe(x, y, strength):
    model = LogisticRegression(C=strength, class_weight="balanced", max_iter=3000)
    return model.fit(x, y)


def tune_probe(x, y, splits):
    scores = []
    out_of_fold_scores = []
    for strength in REGULARIZATION:
        predictions = np.empty(len(y))
        for train, holdout in splits:
            model = fit_probe(x[train], y[train], strength)
            predictions[holdout] = model.decision_function(x[holdout])
        scores.append(balanced_accuracy_score(y, predictions >= 0))
        out_of_fold_scores.append(predictions)
    selected = int(np.argmax(scores))
    return REGULARIZATION[selected], out_of_fold_scores[selected]


def choose_threshold(y, margins):
    candidates = np.unique(np.r_[0, np.quantile(margins, np.linspace(.25, .75, 21))])
    return float(max(candidates, key=lambda threshold: (
        balanced_accuracy_score(y, margins >= threshold), -abs(threshold),
    )))


def summarize(y, score):
    predicted = score >= 0
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "n": len(y),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, score)),
        "accuracy": float(np.mean(y == predicted)),
        "ai_recall": float(tp / (tp + fn)),
        "human_recall": float(tn / (tn + fp)),
        "confusion_tn_fp_fn_tp": [int(v) for v in (tn, fp, fn, tp)],
    }


def bootstrap_deltas(y, groups, scores):
    rng = np.random.default_rng(SEED)
    by_group = [np.flatnonzero(groups == group) for group in sorted(set(groups))]
    draws = []
    for sample in rng.integers(0, len(by_group), size=(2000, len(by_group))):
        indices = np.concatenate([by_group[index] for index in sample])
        labels = y[indices]
        if len(np.unique(labels)) < 2:
            continue
        values = [
            (np.mean(score[indices][labels == 0] < 0) + np.mean(score[indices][labels == 1] >= 0)) / 2
            for score in scores.values()
        ]
        draws.append(values + [values[0] - values[1]])
    ranges = np.percentile(draws, (2.5, 97.5), axis=0).T.tolist()
    return dict(zip([*scores, "probe_video_minus_zero_video"], ranges))


def feature_tables(rows):
    with np.load(TEXT_FEATURES) as text:
        prompt_features = {name: text[name] for name in MODALITIES}
    vectors = {name: [] for name in MODALITIES}
    zero_shot = {name: [] for name in MODALITIES}
    for row in rows:
        path = FEATURE_DIR / (row["id"] + ".npz")
        with np.load(path) as arrays:
            for name in MODALITIES:
                windows = arrays[name]
                vectors[name].append(unit(windows.mean(axis=0)))
                similarity = windows @ prompt_features[name].T
                zero_shot[name].append(np.mean(similarity[:, 3:]) - np.mean(similarity[:, :3]))
    pooled = {name: np.stack(values) for name, values in vectors.items()}
    material = {
        "probe_video": pooled["video"],
        "probe_joint": pooled["joint"],
        "probe_audio": pooled["audio"],
        "probe_late_fusion": np.concatenate((pooled["video"], pooled["audio"]), axis=1) / np.sqrt(2),
        "style_only": np.array([[row["type"] == style for style in STYLES] for row in rows], dtype=float),
    }
    return material, {f"zero_{name}": np.array(values) for name, values in zero_shot.items()}


def main():
    all_rows = read_rows()
    all_ids = {row["id"] for row in all_rows}
    rows = [row for row in all_rows if row["video"] in {"ai", "human"}]
    metadata = json.loads((RESULTS / "metadata.json").read_text(encoding="utf-8"))
    if {record["id"] for record in metadata} != all_ids:
        raise ValueError("Creator and frame-hash metadata does not match the dataset")
    grouped, pairs = build_groups(metadata)
    y = np.array([row["video"] == "ai" for row in rows], dtype=int)
    styles = np.array([row["type"] for row in rows])
    audio_labels = np.array([row["audio"] for row in rows])
    groups = np.array([grouped[row["id"]] for row in rows])
    features, scores = feature_tables(rows)
    scores["always_ai"] = np.ones(len(rows))
    trained = {}
    strengths = {}
    splits = grouped_splits(y, styles, groups, 5, SEED)
    inner_splits = [
        grouped_splits(y[train], styles[train], groups[train], 4, SEED + fold + 1)
        for fold, (train, _) in enumerate(splits)
    ]
    deployment_splits = grouped_splits(y, styles, groups, 4, SEED + 99)
    fold_ids = np.zeros(len(rows), dtype=int)
    fold_counts = []
    calibration = np.empty(len(rows))
    calibration_thresholds = []
    for fold, (train, holdout) in enumerate(splits):
        fold_ids[holdout] = fold + 1
        fold_counts.append({"fold": fold + 1, "human": int(np.sum(y[holdout] == 0)),
                            "ai": int(np.sum(y[holdout] == 1)), "groups": len(set(groups[holdout]))})
    for name, x in features.items():
        prediction = np.empty(len(rows))
        strengths[name] = []
        for fold, (train, holdout) in enumerate(splits):
            strength, inner_margins = tune_probe(x[train], y[train], inner_splits[fold])
            strengths[name].append(strength)
            model = fit_probe(x[train], y[train], strength)
            prediction[holdout] = model.decision_function(x[holdout])
            if name == PRIMARY:
                threshold = choose_threshold(y[train], inner_margins)
                calibration_thresholds.append(threshold)
                calibration[holdout] = prediction[holdout] - threshold
        scores[name] = prediction
        if name != "style_only":
            strength, deployment_margins = tune_probe(x, y, deployment_splits)
            final = fit_probe(x, y, strength)
            trained[name] = {"C": strength, "weights": final.coef_[0].tolist(),
                             "intercept": float(final.intercept_[0])}
            if name == PRIMARY:
                threshold = choose_threshold(y, deployment_margins)
                trained["probe_video_calibrated"] = dict(
                    trained[name], intercept=trained[name]["intercept"] - threshold, threshold=threshold,
                )
        print(f"{name}: {summarize(y, prediction)}", flush=True)
    scores["probe_video_calibrated"] = calibration

    style_transfer = {}
    for style in STYLES:
        holdout = styles == style
        train = (~holdout) & (~np.isin(groups, groups[holdout]))
        x = features[PRIMARY]
        model = fit_probe(x[train], y[train], 1)
        style_transfer[style] = {
            "train_n": int(np.sum(train)),
            "probe_video": summarize(y[holdout], model.decision_function(x[holdout])),
            "zero_video": summarize(y[holdout], scores["zero_video"][holdout]),
        }

    slices = {f"style/{style}": styles == style for style in STYLES}
    slices["human_audio"] = audio_labels == "human"
    slices["ai_audio"] = audio_labels == "ai"
    slices["sound_effects"] = audio_labels == "sound effects"
    slices["audio_label_disagrees"] = ((audio_labels == "ai") & (y == 0)) | ((audio_labels == "human") & (y == 1))
    metrics = {name: summarize(y, score) for name, score in scores.items()}
    contrasts = {
        name: {method: summarize(y[mask], score[mask]) for method, score in scores.items()}
        for name, mask in slices.items()
    }
    author_count = len({record["creator"] for record in metadata if record["creator"]})
    group_sizes = Counter(groups)
    metadata_summary = {
        "creator_known": sum(bool(record["creator"]) for record in metadata),
        "distinct_creators": author_count,
        "labeled_groups": len(group_sizes),
        "largest_group": max(group_sizes.values()),
        "potential_duplicate_pairs": pairs,
        "folds": fold_counts,
        "uncertain_excluded": len(all_rows) - len(rows),
    }
    report = {
        "checkpoint": CHECKPOINT,
        "checkpoint_revision": REVISION,
        "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "sampling": {"window_centers": WINDOW_CENTERS, "window_seconds": WINDOW_SECONDS,
                     "frames_per_window": FRAMES_PER_WINDOW},
        "zero_shot_prompts_human_then_ai": PROMPTS,
        "fold_seed": SEED,
        "grouping": metadata_summary,
        "metrics": metrics,
        "slices": contrasts,
        "bootstrap_balanced_accuracy_95_percent": bootstrap_deltas(y, groups, {
            name: scores[name] for name in (
                PRIMARY, "zero_video", "probe_joint", "probe_audio", "probe_late_fusion", "probe_video_calibrated"
            )
        }),
        "leave_one_style_out": style_transfer,
        "fold_C": strengths,
        "exploratory_video_thresholds_by_outer_fold": calibration_thresholds,
    }
    (RESULTS / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / "linear_probes.json").write_text(
        json.dumps({"checkpoint_revision": REVISION, "default": PRIMARY, "models": trained}, indent=2), encoding="utf-8",
    )
    fields = ["id", "url", "video", "audio", "type", "group", "outer_fold", *scores]
    with (RESULTS / "held_out_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(dict(
                row, group=groups[index], outer_fold=fold_ids[index],
                **{name: float(score[index]) for name, score in scores.items()},
            ))
    print(json.dumps({"grouping": metadata_summary, "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
