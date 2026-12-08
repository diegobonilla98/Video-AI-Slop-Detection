import csv
import hashlib
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from experiment.embed_external_aigvdet import EXTERNAL_FEATURES as EXTERNAL_PE
from experiment.embed_independent_modalities import (
    AUDIO_MODEL, AUDIO_REVISION, EXTERNAL_FEATURES, FEATURES, VIDEO_FRAMES, VIDEO_MODEL, VIDEO_REVISION,
)
from experiment.embed_pe_av import FEATURE_DIR, FRAMES_PER_WINDOW, REVISION, WINDOW_CENTERS, WINDOW_SECONDS
from experiment.evaluate_pe_av import SEED, unit
from experiment.inspect_dataset import DATASET, RESULTS, read_rows
from experiment.train_slop_probabilities import C, encode_label, folds_for, predict, predict_margins, train, union_labels


BASELINE = "pe_av_both"
INDEPENDENT = "videomae_ast"
PAIRS = {
    BASELINE: ("pe_av", "pe_av"),
    INDEPENDENT: ("videomae", "ast"),
    "pe_av_video_ast": ("pe_av", "ast"),
    "videomae_pe_av_audio": ("videomae", "pe_av"),
}
RULES = ("max", "noisy_or", "learned_dependence")
THRESHOLDS = np.linspace(.50, .90, 17)
BOOTSTRAPS = 2000


def load_features(rows, directory):
    embeddings = {"video": [], "audio": []}
    for row in rows:
        with np.load(directory / (row["id"] + ".npz")) as stored:
            for name in embeddings:
                pooled = unit(stored[name].mean(axis=0))
                if not np.isfinite(pooled).all() or np.linalg.norm(pooled) < .99:
                    raise ValueError(f"Bad {name} embedding for {row['id']}")
                embeddings[name].append(pooled)
    return {name: np.stack(values) for name, values in embeddings.items()}


def fuse(probabilities, rule):
    if rule == "max":
        return probabilities[:, :2].max(axis=1)
    if rule == "noisy_or":
        return 1 - np.prod(1 - probabilities[:, :2], axis=1)
    return probabilities[:, 2]


def operating_threshold(y, scores):
    return float(max(THRESHOLDS, key=lambda threshold: balanced_accuracy_score(y, scores >= threshold)))


def bacc(y, flagged):
    return float(.5 * (flagged[y == 1].mean() + (~flagged[y == 0]).mean()))


def joint_predictions(rows, labels, groups, folds, union):
    features = []
    for row in rows:
        with np.load(FEATURE_DIR / (row["id"] + ".npz")) as stored:
            features.append(unit(stored["joint"].mean(axis=0)))
    x = np.stack(features)
    scores, boundaries = np.empty(len(rows)), np.empty(len(rows))

    def margins(train_ids, evaluate_ids):
        classifier = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
        classifier.fit(x[train_ids], union[train_ids])
        deviation = max(float(np.std(classifier.decision_function(x[train_ids]))), .01)
        return classifier.decision_function(x[evaluate_ids]) / deviation

    for fold in sorted(set(folds)):
        test = np.flatnonzero(folds == fold)
        training = np.flatnonzero(folds != fold)
        valid = union[training] >= 0
        inside = folds_for(labels[training], groups[training], 4, SEED + int(fold))
        out_of_fold = np.empty(len(training))
        for inner_train, inner_test in inside:
            out_of_fold[inner_test] = margins(training[inner_train[valid[inner_train]]], training[inner_test])
        calibration = LogisticRegression(C=1, max_iter=1000)
        calibration.fit(out_of_fold[valid, None], union[training][valid])
        in_probabilities = calibration.predict_proba(out_of_fold[valid, None])[:, 1]
        boundaries[test] = operating_threshold(union[training][valid], in_probabilities)
        scores[test] = calibration.predict_proba(margins(training[valid], test)[:, None])[:, 1]
    return scores, boundaries


def summary(y, score, flags=None):
    result = {
        "n": int(len(y)),
        "roc_auc": float(roc_auc_score(y, score)),
        "average_precision": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
    }
    if flags is not None:
        result.update(
            balanced_accuracy=bacc(y, flags),
            recall=float(flags[y == 1].mean()),
            specificity=float((~flags[y == 0]).mean()),
            flagged=int(flags.sum()),
        )
    return result


def compare_bootstrap(labels, groups, predictions, flags, comparisons):
    rng = np.random.default_rng(SEED)
    by_group = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    draws = {name: [] for name, _, _ in comparisons}
    used = sorted({method for _, first, second in comparisons for method in (first, second)})
    for sample in rng.integers(len(by_group), size=(BOOTSTRAPS, len(by_group))):
        indices = np.concatenate([by_group[index] for index in sample])
        y = labels[indices]
        if np.unique(y).size < 2:
            continue
        scores = {
            method: np.array([
                roc_auc_score(y, predictions[method][indices]),
                bacc(y, flags[method][indices]),
                np.mean((predictions[method][indices] - y) ** 2),
            ])
            for method in used
        }
        for name, first, second in comparisons:
            draws[name].append(scores[first] - scores[second])
    return {
        name: dict(zip(("roc_auc", "balanced_accuracy", "brier"),
                       np.percentile(values, [2.5, 97.5], axis=0).T.tolist()))
        for name, values in draws.items()
    }


def visual_transfer(short_features, labels, groups, silent):
    files = sorted(EXTERNAL_FEATURES.glob("*.npz"))
    if not files:
        return None
    if len(files) != 100:
        raise ValueError("Incomplete external visual features")
    report = {}
    external_predictions = {}
    external_labels = None
    for name, directory in ((BASELINE, EXTERNAL_PE), (INDEPENDENT, EXTERNAL_FEATURES)):
        features = short_features[name]
        model = train(features, labels, groups, np.arange(len(labels)), silent, SEED + 99)
        vectors, expected = [], []
        for file in files:
            with np.load(directory / file.name) as arrays:
                vectors.append(unit(arrays["video"].mean(axis=0)))
                expected.append(int(arrays["label"]))
        if external_labels is None:
            external_labels = np.array(expected)
        elif not np.array_equal(external_labels, expected):
            raise ValueError("External labels do not match")
        count = len(expected)
        probability, _ = predict(
            [np.stack(vectors), np.zeros((count, features[1].shape[-1]))], model, np.ones(count, dtype=bool),
        )
        external_predictions[name] = probability[:, 0]
        report[name] = summary(external_labels, probability[:, 0], probability[:, 0] >= .5)
    with (RESULTS / "independent_encoders_external_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["clip", "video_label", *external_predictions])
        writer.writerows(zip([path.stem for path in files], external_labels, *external_predictions.values()))
    return report


def main():
    rows = read_rows()
    ids = [row["id"] for row in rows]
    baseline_file = RESULTS / "slop_probability_predictions.csv"
    with baseline_file.open(newline="", encoding="utf-8") as file:
        old = {row["id"]: row for row in csv.DictReader(file)}
    groups = np.array([old[video_id]["group"] for video_id in ids])
    folds = np.array([int(old[video_id]["outer_fold"]) for video_id in ids])
    labels = np.array([[encode_label(row["video"]), encode_label(row["audio"])] for row in rows])
    silent = np.array([row["audio"] == "no sound" for row in rows])
    union = union_labels(labels)
    known_union = union >= 0
    pe = load_features(rows, FEATURE_DIR)
    independent = load_features(rows, FEATURES)
    sources = {"pe_av": pe, "videomae": independent, "ast": independent}
    all_pairs = {key: [sources[v]["video"], sources[a]["audio"]] for key, (v, a) in PAIRS.items()}
    probabilities = {}
    thresholds = {}
    modality = {}
    for pair, features in all_pairs.items():
        scores = {rule: np.empty(len(rows)) for rule in RULES}
        boundaries = {rule: np.empty(len(rows)) for rule in RULES}
        split_scores = np.empty((len(rows), 2))
        for fold in sorted(set(folds)):
            test = np.flatnonzero(folds == fold)
            training = np.flatnonzero(folds != fold)
            if set(groups[training]) & set(groups[test]):
                raise ValueError("Creator leakage between held-out and training folds")
            model = train(features, labels, groups, training, silent, SEED + int(fold), return_oof=True)
            in_probabilities, _ = predict_margins(model["oof_margins"], model, silent[training])
            test_probabilities, _ = predict([x[test] for x in features], model, silent[test])
            split_scores[test] = test_probabilities[:, :2]
            for rule in RULES:
                scores[rule][test] = fuse(test_probabilities, rule)
                inside_known = known_union[training]
                expected_threshold = operating_threshold(union[training][inside_known], fuse(in_probabilities, rule)[inside_known])
                boundaries[rule][test] = expected_threshold
                if rule == "learned_dependence" and model["flag_threshold"] != expected_threshold:
                    raise ValueError("Threshold no longer matches the original training protocol")
        modality[pair] = split_scores
        for rule in RULES:
            name = f"{pair}/{rule}"
            probabilities[name] = scores[rule]
            thresholds[name] = boundaries[rule]
        print(f"Finished {pair}", flush=True)

    original = f"{BASELINE}/learned_dependence"
    saved = np.array([float(old[video_id]["either"]) for video_id in ids])
    saved_thresholds = np.array([float(old[video_id]["flag_threshold"]) for video_id in ids])
    np.testing.assert_allclose(probabilities[original], saved, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(thresholds[original], saved_thresholds)
    probabilities["pe_av_joint_embedding"], thresholds["pe_av_joint_embedding"] = joint_predictions(
        rows, labels, groups, folds, union,
    )
    flags = {name: probability >= thresholds[name] for name, probability in probabilities.items()}
    modes = ["visual", "audio"]
    modality_results = {
        name: {mode: summary(labels[labels[:, j] >= 0, j], view[labels[:, j] >= 0, j])
               for j, mode in enumerate(modes)}
        for name, view in modality.items() if name in {BASELINE, INDEPENDENT}
    }
    comparisons = [
        ("independent_max_minus_current", f"{INDEPENDENT}/max", original),
        ("independent_max_minus_pe_av_max", f"{INDEPENDENT}/max", f"{BASELINE}/max"),
        ("independent_noisy_or_minus_pe_av_noisy_or", f"{INDEPENDENT}/noisy_or", f"{BASELINE}/noisy_or"),
    ]
    exploratory = [
        ("hybrid_max_minus_current", "pe_av_video_ast/max", original),
        ("hybrid_max_minus_pe_av_max", "pe_av_video_ast/max", f"{BASELINE}/max"),
    ]
    report = {
        "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "protocol": {"clips": len(rows), "creator_groups": len(set(groups)), "outer_folds": len(set(folds)),
                     "bootstrap_creator_resamples": BOOTSTRAPS,
                     "primary_comparison": "VideoMAE + AST with max vs current PE-AV with learned dependence",
                     "windows_seconds": WINDOW_SECONDS, "window_centers": WINDOW_CENTERS,
                     "video_frames_pe_av": FRAMES_PER_WINDOW, "video_frames_videomae": VIDEO_FRAMES,
                     "source_of_outer_folds": baseline_file.name,
                     "original_predictions_reproduced": True,
                     "exploratory_intervals": [name for name, _, _ in exploratory]},
        "checkpoints": {"pe_av": ["facebook/pe-av-large", REVISION],
                        "video": [VIDEO_MODEL, VIDEO_REVISION], "audio": [AUDIO_MODEL, AUDIO_REVISION]},
        "per_modality": modality_results,
        "either": {
            name: summary(union[known_union], score[known_union], flags[name][known_union])
            for name, score in probabilities.items()
        },
        "paired_95_percent_bootstrap_intervals": compare_bootstrap(
            union[known_union], groups[known_union],
            {name: values[known_union] for name, values in probabilities.items()},
            {name: values[known_union] for name, values in flags.items()}, comparisons + exploratory,
        ),
        "external_aigvdet_visual_only": visual_transfer(all_pairs, labels, groups, silent),
    }
    report_path = RESULTS / "independent_encoders_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    fields = ["id", "group", "outer_fold", "visual_label", "audio_label", "either_label"]
    with (RESULTS / "independent_encoders_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*fields, *[f"{pair}/{mode}" for pair in modality for mode in modes],
                         *probabilities, *[f"{name}/threshold" for name in probabilities]])
        writer.writerows(zip(ids, groups, folds, *labels.T, union,
                             *(column for values in modality.values() for column in values.T),
                             *probabilities.values(), *thresholds.values()))
    print(report_path)
    for name, stats in report["either"].items():
        print(f"{name}: AUC {stats['roc_auc']:.3f} | BA {stats['balanced_accuracy']:.3f} | Brier {stats['brier']:.3f}")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
