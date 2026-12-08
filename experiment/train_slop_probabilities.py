import csv
import hashlib
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from experiment.embed_pe_av import FEATURE_DIR, REVISION
from experiment.evaluate_pe_av import SEED, build_groups, unit
from experiment.inspect_dataset import DATASET, RESULTS, read_rows


MODEL_PATH = RESULTS / "slop_probability_model.json"
EVALUATION_PATH = RESULTS / "slop_probability_evaluation.json"
C = 10
FLAG_THRESHOLD = .5
TARGETS = ("visual", "audio", "either")
STATES = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])


def encode_label(value):
    return {"ai": 1, "human": 0, "no sound": 0}.get(value, -1)


def union_labels(labels):
    return np.where(np.any(labels == 1, axis=1), 1, np.where(np.all(labels == 0, axis=1), 0, -1))


def state_probabilities(margins, calibration, dependence):
    offset, slope = np.asarray(calibration).T
    visual, audio = expit(offset + slope * margins).T
    independent = visual * audio
    lower = np.maximum(0, visual + audio - 1)
    upper = np.minimum(visual, audio)
    both = independent + dependence * (upper - independent if dependence >= 0 else independent - lower)
    return np.column_stack((1 - visual - audio + both, visual - both, audio - both, both)).clip(0, 1)


def event_probabilities(states):
    return np.column_stack((states[:, 1] + states[:, 3], states[:, 2] + states[:, 3], 1 - states[:, 0]))


def fit_calibrator(margins, labels):
    calibration = []
    for index in range(2):
        known = labels[:, index] >= 0
        mapped = LogisticRegression(C=1, max_iter=1000).fit(
            margins[known, index:index + 1], labels[known, index],
        )
        calibration.append([float(mapped.intercept_[0]), max(0., float(mapped.coef_[0, 0]))])
    compatible = np.all((labels[:, None, :] < 0) | (labels[:, None, :] == STATES), axis=-1)

    def loss(dependence):
        probability = np.sum(state_probabilities(margins, calibration, dependence) * compatible, axis=1)
        return -np.mean(np.log(np.maximum(probability, 1e-12))) + .02 * dependence ** 2

    result = minimize_scalar(loss, method="bounded", bounds=(-.98, .98))
    if not result.success:
        raise ValueError(f"Probability calibration failed: {result.message}")
    return calibration, float(result.x)


def folds_for(labels, groups, count, seed):
    strata = np.array([f"{v}/{a}" if v >= 0 and a >= 0 else "partial" for v, a in labels])
    _, strat, counts = np.unique(strata, return_inverse=True, return_counts=True)
    strat[counts[strat] < count] = int(np.argmax(counts))
    best = None
    best_loss = np.inf
    labels_with_union = np.column_stack((labels, union_labels(labels)))
    events = np.concatenate((labels_with_union == 0, labels_with_union == 1), axis=1)
    target = np.sum(events, axis=0) / count
    for next_seed in range(seed, seed + 24):
        splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=next_seed)
        splits = list(splitter.split(events, strat, groups))
        support = np.array([np.sum(events[test], axis=0) for _, test in splits])
        if np.any(support == 0):
            continue
        loss = np.sum((support - target) ** 2 / target)
        if loss < best_loss:
            best, best_loss = splits, loss
    if best is None or any(set(groups[train]) & set(groups[test]) for train, test in best):
        raise ValueError("Unable to make balanced creator-disjoint folds")
    return best


def fit_probes(features, labels, train, silent):
    probes = []
    for index in range(2):
        available = (labels[train, index] >= 0) & (~silent[train] if index == 1 else True)
        known = train[available]
        estimator = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
        estimator.fit(features[index][known], labels[known, index])
        scale = max(float(np.std(estimator.decision_function(features[index][known]))), .01)
        probes.append({"weights": (estimator.coef_[0] / scale).tolist(),
                       "intercept": float(estimator.intercept_[0] / scale)})
    return probes


def probe_margins(features, probes):
    return np.column_stack([
        x @ np.array(probe["weights"]) + probe["intercept"] for x, probe in zip(features, probes)
    ])


def train(features, labels, groups, indices, silent, seed, return_oof=False):
    inside = folds_for(labels[indices], groups[indices], 4, seed)
    margins = np.empty((len(indices), 2))
    for train_inner, held_inner in inside:
        probes = fit_probes(features, labels, indices[train_inner], silent)
        margins[held_inner] = probe_margins([x[indices[held_inner]] for x in features], probes)
    audible = ~silent[indices]
    calibration, dependence = fit_calibrator(margins[audible], labels[indices][audible])
    known_video = labels[indices, 0] >= 0
    visual = LogisticRegression(C=1, max_iter=1000).fit(
        margins[known_video, :1], labels[indices[known_video], 0],
    )
    targets = union_labels(labels[indices])
    known_union = targets >= 0
    predicted_union = event_probabilities(state_probabilities(margins, calibration, dependence))[:, 2]
    if np.any(~audible):
        predicted_union[~audible] = visual.predict_proba(margins[~audible, :1])[:, 1]
    thresholds = np.linspace(.50, .90, 17)
    flag_threshold = max(thresholds, key=lambda threshold: balanced_accuracy_score(
        targets[known_union], predicted_union[known_union] >= threshold,
    ))
    model = {
        "probes": fit_probes(features, labels, indices, silent),
        "calibration": calibration,
        "dependence": dependence,
        "visual_calibration": [float(visual.intercept_[0]), float(visual.coef_[0, 0])],
        "flag_threshold": float(flag_threshold),
        "checkpoint_revision": REVISION,
    }
    if return_oof:
        model["oof_margins"] = margins
    return model


def predict(features, model, visual_only):
    return predict_margins(probe_margins(features, model["probes"]), model, visual_only)


def predict_margins(margins, model, visual_only):
    states = state_probabilities(margins, model["calibration"], model["dependence"])
    b, w = model["visual_calibration"]
    visual = expit(b + w * margins[visual_only, 0])
    states[visual_only] = np.column_stack((1 - visual, visual, np.zeros_like(visual), np.zeros_like(visual)))
    return event_probabilities(states), states


def read_embeddings(rows):
    stored = [[], []]
    for row in rows:
        with np.load(FEATURE_DIR / (row["id"] + ".npz")) as arrays:
            for index, key in enumerate(("video", "audio")):
                stored[index].append(unit(arrays[key].mean(axis=0)))
    return [np.stack(values) for values in stored]


def metrics(y, probability):
    predicted = probability >= FLAG_THRESHOLD
    bounds = np.linspace(0, 1, 6)
    calibration = []
    for left, right in zip(bounds, bounds[1:]):
        mask = (probability >= left) & ((probability < right) | ((right == 1) & (probability == 1)))
        if np.any(mask):
            calibration.append({"mean_probability": float(probability[mask].mean()),
                                "observed_rate": float(y[mask].mean()), "n": int(mask.sum())})
    return {"n": len(y), "positive": int(y.sum()), "roc_auc": float(roc_auc_score(y, probability)),
            "average_precision": float(average_precision_score(y, probability)),
            "brier": float(brier_score_loss(y, probability)),
            "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, predicted)),
            "recall_at_0_5": float(predicted[y == 1].mean()),
            "specificity_at_0_5": float((~predicted[y == 0]).mean()),
            "calibration": calibration}


def main():
    rows = read_rows()
    metadata = json.loads((RESULTS / "metadata.json").read_text(encoding="utf-8"))
    group_map, _ = build_groups(metadata)
    groups = np.array([group_map[row["id"]] for row in rows])
    labels = np.array([[encode_label(row["video"]), encode_label(row["audio"])] for row in rows])
    silent = np.array([row["audio"] == "no sound" for row in rows])
    features = read_embeddings(rows)
    scores = np.empty((len(rows), 3))
    fold_ids = np.zeros(len(rows), dtype=int)
    fold_thresholds = np.empty(len(rows))
    for index, (outer_train, outer_test) in enumerate(folds_for(labels, groups, 5, SEED), start=1):
        model = train(features, labels, groups, outer_train, silent, SEED + index)
        scores[outer_test], _ = predict([x[outer_test] for x in features], model, silent[outer_test])
        fold_ids[outer_test] = index
        fold_thresholds[outer_test] = model["flag_threshold"]
    events = np.column_stack((labels, union_labels(labels)))
    visible = events >= 0
    model = train(features, labels, groups, np.arange(len(rows)), silent, SEED + 99)
    union = visible[:, 2]
    union_y = events[union, 2]
    flag = scores[union, 2] >= fold_thresholds[union]
    report = {
        "checkpoint_revision": REVISION,
        "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "grouped_outer_folds": 5, "distinct_creator_groups": len(set(groups)),
        "training_rows": len(rows), "deployment_threshold": model["flag_threshold"],
        "operating_point": {"n": int(union.sum()), "balanced_accuracy": float(balanced_accuracy_score(union_y, flag)),
                            "recall": float(flag[union_y == 1].mean()),
                            "specificity": float((~flag[union_y == 0]).mean())},
        "metrics": {name: metrics(events[visible[:, j], j], scores[visible[:, j], j])
                    for j, name in enumerate(TARGETS)},
    }
    EVALUATION_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    fields = ["id", "group", "outer_fold", "video_label", "audio_label", "union_label",
              *TARGETS, "flag_threshold", "flagged"]
    with (RESULTS / "slop_probability_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(zip([row["id"] for row in rows], groups, fold_ids, *events.T, *scores.T,
                             fold_thresholds, scores[:, 2] >= fold_thresholds))
    MODEL_PATH.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(json.dumps({key: {k: v for k, v in data.items() if k != "calibration"}
                      for key, data in report["metrics"].items()}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
