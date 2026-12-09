"""Reproduce the fixed creator folds and evaluate compact audio/visual branches."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from experiment.embed_external_aigvdet import EXTERNAL_FEATURES
from experiment.embed_independent_modalities import FEATURES as INDEPENDENT
from experiment.embed_pe_av import FEATURE_DIR, REVISION
from experiment.embed_spark_students import AUDIO, RESEARCH, VISION, FRAMES
from experiment.evaluate_pe_av import SEED, unit
from experiment.inspect_dataset import RESULTS, read_rows
from experiment.train_slop_probabilities import C, MODEL_PATH, fit_calibrator, folds_for, predict_margins

TARGETS = ("visual", "audio", "either")
CUTS = np.linspace(.50, .90, 17)
LOCKED = .775
MODES = ("hard", "logit", "embedding")


def dataset():
    rows = read_rows()
    with (RESULTS / "slop_probability_predictions.csv").open(newline="") as file:
        by_id = {row["id"]: row for row in csv.DictReader(file)}
    records = [by_id[row["id"]] for row in rows]
    labels = np.array([[int(row[key + "_label"]) for key in ("video", "audio", "union")]
                       for row in records])
    groups = np.array([row["group"] for row in records])
    folds = np.array([int(row["outer_fold"]) for row in records])
    styles = np.array([row["type"] for row in rows])
    reference = np.array([[float(row[key]) for key in TARGETS] for row in records])
    thresholds = np.array([float(row["flag_threshold"]) for row in records])
    assert len(set(zip(groups, folds))) == len(set(groups))
    return rows, labels, groups, folds, styles, reference, thresholds


def pool(excerpts):
    return unit(excerpts.mean(axis=0))


def read_branch(directory, field, rows, status=False, raw=False, optional=False):
    data = []
    statuses = []
    ids = [row["id"] for row in rows]
    for clip in ids:
        path = directory / (clip + ".npz")
        if not path.exists():
            if optional:
                return None, None
            raise FileNotFoundError(path)
        with np.load(path) as arrays:
            data.append(arrays[field] if field in arrays else None)
            if status:
                statuses.append(str(arrays["audio_status"]))
    shape = next(x.shape for x in data if x is not None)
    vectors = [np.zeros(shape, dtype=np.float32) if x is None else x for x in data]
    pooled = np.stack([x.mean(axis=0) if raw else pool(x) for x in vectors]).astype(np.float64)
    return pooled, np.array(statuses) != "scored" if status else None


def linear_head(features, labels, training):
    model = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
    model.fit(features[training], labels[training])
    scale = max(float(np.std(model.decision_function(features[training]))), .01)
    return model.coef_[0] / scale, float(model.intercept_[0] / scale)


def fit_branch(features, teacher, label, train, available, mode, standardize=False):
    known = train[(label[train] >= 0) & available[train]]
    use = train[available[train]]
    offset = features[use].mean(axis=0) if standardize else np.zeros(features.shape[1])
    scale = (features[use].std(axis=0).clip(1e-4) * np.sqrt(features.shape[1])
             if standardize else np.ones(features.shape[1]))
    x = ((features - offset) / scale).clip(-20, 20)
    weights, bias = linear_head(x, label, known)
    if mode == "logit":
        teacher_w, teacher_b = linear_head(teacher, label, known)
        soft = teacher[use] @ teacher_w + teacher_b
        ridge = Ridge(alpha=.25, solver="cholesky").fit(x[use], soft)
        weights, bias = .7 * weights + .3 * ridge.coef_, .7 * bias + .3 * ridge.intercept_
    model = {"offset": offset.tolist(), "scale": scale.tolist()}
    if mode == "embedding":
        ridge = Ridge(alpha=.25, solver="cholesky").fit(x[use], teacher[use])
        projected = unit(ridge.predict(x))
        embedded_w, embedded_b = linear_head(projected, label, known)
        weights, bias = weights * .7, bias * .7
        model["embedding"] = {"weights": ridge.coef_.astype(np.float32).tolist(),
                              "intercept": ridge.intercept_.tolist(),
                              "probe": (embedded_w * .3).tolist(), "bias": embedded_b * .3}
    model.update(weights=weights.tolist(), bias=float(bias))
    return model


def branch_margin(features, head):
    x = ((features - head["offset"]) / head["scale"]).clip(-20, 20)
    score = x @ np.asarray(head["weights"]) + head["bias"]
    if "embedding" in head:
        projection = head["embedding"]
        transformed = unit(x @ np.asarray(projection["weights"]).T + projection["intercept"])
        score += transformed @ np.asarray(projection["probe"]) + projection["bias"]
    return score


def calibration(margins, label, silent):
    cal, dependence = fit_calibrator(margins[~silent], label[~silent, :2])
    known = label[:, 0] >= 0
    visual = LogisticRegression(C=1, max_iter=1000).fit(margins[known, :1], label[known, 0])
    result = {"calibration": cal, "dependence": dependence,
              "visual_calibration": [float(visual.intercept_[0]), float(visual.coef_[0, 0])]}
    scores, _ = predict_margins(margins, result, silent)
    known = label[:, 2] >= 0
    flags = scores[known, 2, None] >= CUTS
    positive = label[known, 2] == 1
    bacc = (flags[positive].mean(axis=0) + (~flags[~positive]).mean(axis=0)) / 2
    result["flag_threshold"] = float(CUTS[np.argmax(bacc)])
    return result


def make_folds(labels, groups, folds):
    for fold in (*np.unique(folds), 0):
        training = np.flatnonzero(folds != fold)
        held = np.flatnonzero(folds == fold)
        splits = folds_for(labels[training, :2], groups[training], 4, SEED + (fold or 99))
        yield int(fold), training, held, splits


def fit_all_folds(features, teacher, label, folds, available, mode, raw):
    result = {}
    for fold, training, held, splits in folds:
        margins = np.empty(len(training))
        for inner, test in splits:
            head = fit_branch(features, teacher, label, training[inner], available, mode, raw)
            margins[test] = branch_margin(features[training[test]], head)
        head = fit_branch(features, teacher, label, training, available, mode, raw)
        result[fold] = (margins, branch_margin(features[held], head), head)
    return result


def metric(label, score, threshold):
    known = label >= 0
    y, p = label[known], score[known]
    positive, negative = y == 1, y == 0
    if not (positive.any() and negative.any()):
        return {"n": len(y), "positive": int(positive.sum())}
    flags = (score >= threshold)[known]
    recall, specificity = float(flags[positive].mean()), float((~flags[negative]).mean())
    return {"n": len(y), "positive": int(positive.sum()), "auc": float(roc_auc_score(y, p)),
            "ap": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p)),
            "bacc": (recall + specificity)/2, "recall": recall, "specificity": specificity}


def summarize(labels, scores, thresholds):
    return {name: metric(labels[:, j], scores[:, j], thresholds if j == 2 else .5)
            for j, name in enumerate(TARGETS)}


def boot_samples(groups, count):
    rng = np.random.default_rng(SEED)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    return [np.concatenate([members[i] for i in take])
            for take in rng.integers(len(members), size=(count, len(members)))]


def bootstrap(labels, reference, ref_threshold, scores, threshold, samples):
    differences = []
    flags = scores[:, 2] >= threshold
    ref_flags = reference[:, 2] >= ref_threshold
    for indices in samples:
        aucs = []
        for j in range(3):
            use = indices[labels[indices, j] >= 0]
            y = labels[use, j]
            aucs.append(roc_auc_score(y, scores[use, j]) - roc_auc_score(y, reference[use, j]))
        diff = (flags[use].astype(float) - ref_flags[use].astype(float))
        aucs.append((diff[y == 1].mean() - diff[y == 0].mean()) / 2)
        differences.append(aucs)
    return dict(zip((*TARGETS, "union_bacc"), np.percentile(differences, [2.5, 97.5], axis=0).T.tolist()))


def reference_branch(name):
    return name.startswith("spark-") or (name.startswith("pe-") and not name.startswith("pe-core-"))


def transfer(branch, key, head, calib):
    if branch in ("pe-large", "spark-bf16"):
        folder = EXTERNAL_FEATURES
        key = "video"
    elif reference_branch(branch):
        folder = RESEARCH / "pe" / branch / "external"
        key = "video"
    else:
        folder = RESEARCH / "students" / branch / "external"
    paths = sorted(folder.glob("*.npz"))
    if len(paths) != 100:
        return None
    vectors, labels = [], []
    for path in paths:
        with np.load(path) as data:
            vectors.append(pool(data[key]))
            labels.append(int(data["label"]))
    b, w = calib["visual_calibration"]
    probabilities = expit(b + w * branch_margin(np.stack(vectors), head))
    report = metric(np.array(labels), probabilities, .5)
    return report, [(p.stem, y, float(prob)) for p, y, prob in zip(paths, labels, probabilities)]


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def run(args):
    rows, labels, groups, folds, styles, reference, ref_threshold = dataset()
    fold_parts = list(make_folds(labels, groups, folds))
    baseline = summarize(labels, reference, ref_threshold)
    args.output.mkdir(parents=True, exist_ok=True)
    persisted = args.output / "models"
    persisted.mkdir(exist_ok=True)
    teacher = [read_branch(FEATURE_DIR, key, rows)[0] for key in ("video", "audio")]
    live = RESEARCH / "reference_bf16" / "features"
    live_teacher, silent = read_branch(live, "audio", rows, status=True, optional=True)
    if silent is None:
        silent = np.array([row["audio"] == "no sound" for row in rows])
    cache = RESEARCH / "students"
    raw = {"audio_cues"}
    visuals = {"pe-large": teacher[0]}
    audios = {"pe-large": teacher[1]}
    ast, _ = read_branch(INDEPENDENT, "audio", rows, optional=True)
    if ast is not None:
        audios["ast"] = ast
    for name in VISION:
        for key in FRAMES:
            values, _ = read_branch(cache / name, key, rows, optional=True)
            if values is not None:
                visuals[f"{name}/{key}"] = values
    for name in (*AUDIO, *(p.name for p in sorted(cache.glob("ast-*")))):
        values, _ = read_branch(cache / name, "sound", rows, optional=True, raw=name in raw)
        if values is not None:
            audios[name] = values
    if live_teacher is not None:
        visuals["spark-bf16"] = read_branch(live, "video", rows)[0]
        audios["spark-bf16"] = live_teacher
    for folder in sorted((RESEARCH / "pe").glob("*")):
        visual, status = read_branch(folder, "video", rows, status=True, optional=True)
        if visual is not None:
            visuals[folder.name] = visual
            audios[folder.name] = read_branch(folder, "audio", rows, optional=True)[0]

    requested = [tuple(tuple(side.split(":")) for side in name.split("+")) for name in args.only]
    branch_results = []
    for j, branches in enumerate((visuals, audios)):
        available = np.ones(len(rows), dtype=bool) if j == 0 else ~silent
        bank = {}
        for name, features in branches.items():
            if requested and name not in {combo[j][0] for combo in requested}:
                continue
            modes = ("hard",) if reference_branch(name) else MODES
            for mode in modes:
                if requested and (name, mode) not in {combo[j] for combo in requested}:
                    continue
                bank[name, mode] = fit_all_folds(features, teacher[j], labels[:, j], fold_parts,
                                                  available, mode, name in raw)
            print(TARGETS[j], name, flush=True)
        branch_results.append(bank)

    combinations = [((a, m1), (b, m2)) for (a, m1), (b, m2) in product(*branch_results)
                    if ((not reference_branch(a) and not reference_branch(b))
                        or m1 == m2 == "hard")]
    if requested:
        combinations = [pair for pair in combinations if pair in requested]
    summary = {}
    all_scores = {}
    all_thresholds = {}
    reports = {}
    fold_models = {}
    for first, second in combinations:
        name = f"{first[0]}:{first[1]}+{second[0]}:{second[1]}"
        flags_at = np.empty(len(rows))
        scores = np.empty((len(rows), 3))
        visual, audio = branch_results[0][first], branch_results[1][second]
        model = None
        fold_models[name] = {}
        for fold, training, held, _ in fold_parts:
            inside = np.column_stack((visual[fold][0], audio[fold][0]))
            calib = calibration(inside, labels[training], silent[training])
            current = {**calib, "visual_head": visual[fold][2], "audio_head": audio[fold][2],
                       "visual_encoder": first[0], "audio_encoder": second[0],
                       "visual_mode": first[1], "audio_mode": second[1], "checkpoint_revision": REVISION}
            if name in args.save_folds:
                fold_models[name][fold] = current
            if fold:
                outside = np.column_stack((visual[fold][1], audio[fold][1]))
                scores[held], _ = predict_margins(outside, calib, silent[held])
                flags_at[held] = calib["flag_threshold"]
            else:
                model = current
        quality = summarize(labels, scores, flags_at)
        locked = metric(labels[:, 2], scores[:, 2], LOCKED)
        loss = {key: baseline[key]["auc"] - quality[key]["auc"] for key in TARGETS}
        bacc_loss = baseline["either"]["bacc"] - quality["either"]["bacc"]
        passes = max(loss.values()) <= .02 and bacc_loss <= .03
        summary[name] = {"metrics": quality, "locked_union": locked, "auc_loss": loss,
                         "bacc_loss": bacc_loss, "passes": passes, "threshold": model["flag_threshold"]}
        all_scores[name] = scores
        all_thresholds[name] = flags_at
        reports[name] = model

    ranked = sorted(summary, key=lambda key: (-summary[key]["passes"],
                    max(0, *summary[key]["auc_loss"].values(), summary[key]["bacc_loss"]),
                    -summary[key]["metrics"]["either"]["auc"]))
    shortlisted = list(dict.fromkeys([*ranked[:18], *[k for k in ranked if summary[k]["passes"]],
                                     "pe-large:hard+pe-large:hard", "spark-bf16:hard+spark-bf16:hard"]))
    available = [key for key in dict.fromkeys([*shortlisted, *args.candidate]) if key in reports]
    samples = boot_samples(groups, args.bootstrap)
    predictions = []
    external_predictions = []
    for key in available:
        result, model = summary[key], reports[key]
        scores = all_scores[key]
        flags_at = all_thresholds[key]
        result["subgroups"] = {str(style): summarize(labels[styles == style], scores[styles == style],
                                                     flags_at[styles == style]) for style in np.unique(styles)}
        if samples:
            result["paired_ci95"] = bootstrap(labels, reference, ref_threshold, scores, flags_at, samples)
        first = model["visual_encoder"].split("/")
        external = transfer(first[0], first[-1], model["visual_head"], model)
        if external:
            result["external_visual"], examples = external
            external_predictions.extend((key, *row) for row in examples)
        predictions.extend(zip([key] * len(rows), [r["id"] for r in rows], groups, folds, styles, *labels.T,
                               *scores.T, flags_at, scores[:, 2] >= flags_at))
        model_path = persisted / (key.replace("/", "_") + ".json")
        write_json(model_path, model)
        result["model"] = str(model_path.relative_to(args.output))
        if fold_models[key]:
            fold_path = model_path.with_suffix(".folds.json")
            write_json(fold_path, fold_models[key])
            result["fold_models"] = str(fold_path.relative_to(args.output))
    for filename, fields, records in (
        ("predictions.csv", ("candidate", "id", "group", "outer_fold", "style", "visual_label", "audio_label",
                             "union_label", *TARGETS, "fold_threshold", "flagged"), predictions),
        ("external_visual.csv", ("candidate", "id", "label", "visual"), external_predictions),
    ):
        with (args.output / filename).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(fields)
            writer.writerows(records)
    write_json(args.output / "quality.json", {
        "reference_historical": baseline, "reference_historical_locked": metric(labels[:, 2], reference[:, 2], LOCKED),
        "locked_threshold": LOCKED, "ranked": ranked, "candidates": summary,
        "distinct_creator_groups": len(set(groups)), "runtime_silent_clips": int(silent.sum()),
        "bootstrap_draws": len(samples), "seed": SEED, "teacher_revision": REVISION})
    for key in ranked[:25]:
        row = summary[key]
        values = [row["metrics"][m]["auc"] for m in TARGETS]
        print(key, np.round(values, 3), round(row["metrics"]["either"]["bacc"], 3),
              "pass" if row["passes"] else "", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESEARCH / "quality")
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--save-folds", action="append", default=[])
    parser.add_argument("--candidate", action="append", default=[])
    parser.add_argument("--bootstrap", type=int, default=0)
    with threadpool_limits(limits=2):
        run(parser.parse_args())
