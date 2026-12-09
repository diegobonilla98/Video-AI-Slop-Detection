"""Verify graph exports against their training features and score fold-safe quantization."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiment.embed_spark_students import RESEARCH
from experiment.evaluate_spark import boot_samples, bootstrap, dataset, metric, summarize
from experiment.export_spark import calibration_data, quantize
from experiment.inspect_dataset import SHORTS
from experiment.spark_artifact import Detector, configure_threads


def scores(detector, visual, audio):
    from experiment.spark_artifact import unit

    return detector.scores(unit(visual.mean(axis=0, keepdims=True)),
                           unit(audio.mean(axis=0, keepdims=True)) if audio is not None else None)[0]


def save_fold_artifacts(args, data):
    dense = args.dense
    full = args.int8
    fold_models = json.loads(args.models.read_text())
    for fold in sorted(int(key) for key in fold_models if int(key)):
        folder = args.output / ("fold-" + str(fold))
        folder.mkdir(exist_ok=True, parents=True)
        for file in ("mel.pt",):
            path = folder / file
            if not path.exists():
                path.symlink_to((full / file).resolve())
        config = json.loads((full / "model.json").read_text())
        config.update(fold_models[str(fold)])
        files = [folder / config["visual_file"], folder / config["audio_file"]]
        if not all(path.exists() for path in files) or not (folder / "model.json").exists():
            mel = torch.jit.load(str(full / "mel.pt"), map_location="cpu").eval()
            vision, audio, calibration_ids = calibration_data(config, mel, fold, args.calibration_clips)
            for path, values in zip(files, (vision, audio)):
                if not path.exists():
                    quantize(dense / path.name, path, values)
            config.update(quantized_calibration_ids=calibration_ids, quantized_outer_fold=fold)
            (folder / "model.json").write_text(json.dumps(config, separators=(",", ":")))
            print(f"Quantized outer fold {fold} using {len(calibration_ids)} training clips", flush=True)
        else:
            config = json.loads((folder / "model.json").read_text())
        rows, _, _, folds, _, _, _ = data
        fold_by_id = {row["id"]: f for row, f in zip(rows, folds)}
        assert all(fold_by_id[clip] != fold for clip in config["quantized_calibration_ids"])
    return fold_models


@torch.inference_mode()
def run(args):
    data = dataset()
    rows, labels, groups, folds, styles, historical, historical_threshold = data
    fold_models = save_fold_artifacts(args, data)
    dense = Detector(args.dense, "cpu", args.threads)
    fp16 = Detector(args.fp16, "cuda", args.threads)
    active_fold = 0
    use = [i for fold in sorted(set(folds)) for i in np.flatnonzero(folds == fold)][:args.limit]
    parity = []
    predictions = []
    for index in use:
        row = rows[index]
        clip = row["id"]
        fold = int(folds[index])
        head = fold_models[str(fold)]
        if fold != active_fold:
            active_fold = fold
            quant = Detector(args.output / f"fold-{fold}", "cpu", args.threads)
        path = SHORTS / (clip + ".mp4")
        windows, _ = dense.decode(path, 4)
        visual, audio, status, _, _ = dense.features(windows)
        half_v, half_a, _, _, _ = fp16.features(windows)
        int_v, int_a, _, _, _ = quant.features(windows)
        v_config = dense.config["visual_encoder"].split("/")
        a_config = dense.config["audio_encoder"]
        with np.load(RESEARCH / "students" / v_config[0] / (clip + ".npz")) as stored:
            original_v = stored[v_config[1]]
        with np.load(RESEARCH / "students" / a_config / (clip + ".npz")) as stored:
            original_a = stored["sound"] if audio is not None else None
        quant_scores = scores(quant, int_v, int_a)
        for detector in (dense, fp16):
            detector.config.update(head)
        original_scores = scores(dense, original_v, original_a)
        dense_scores = scores(dense, visual, audio)
        fp16_scores = scores(fp16, half_v, half_a)
        threshold = head["flag_threshold"]
        predictions.append([clip, fold, groups[index], status, threshold, *labels[index],
                            *historical[index], *original_scores, *dense_scores, *fp16_scores, *quant_scores])
        parity.append([*np.abs(dense_scores - original_scores), *np.abs(fp16_scores - original_scores),
                       *np.abs(quant_scores - original_scores)])
        if len(predictions) % 25 == 0:
            print(f"Verified {len(predictions)}/{len(use)} clips", flush=True)

    scores_all = np.array([row[11:] for row in predictions]).reshape(len(use), 4, 3)
    thresholds = np.array([row[4] for row in predictions])
    measures = np.asarray(parity).reshape(-1, 3, 3)
    names = ("training", "onnx_fp32", "torchscript_fp16", "onnx_int8")
    performance = {}
    samples = boot_samples(groups[use], args.bootstrap) if args.limit is None else []
    for j, name in enumerate(names):
        values = scores_all[:, j]
        scores_original = scores_all[:, 0]
        performance[name] = {
            "metrics": summarize(labels[use], values, thresholds),
            "union_locked_0775": metric(labels[use, 2], values[:, 2], .775),
            "flag_changes_from_training": int(np.count_nonzero((values[:, 2] >= thresholds) !=
                                                               (scores_original[:, 2] >= thresholds))),
        }
        if j:
            performance[name]["abs_diff_max"] = measures[:, j-1].max(axis=0).tolist()
            performance[name]["abs_diff_p95"] = np.percentile(measures[:, j-1], 95, axis=0).tolist()
        if samples:
            performance[name]["paired_ci95_historical"] = bootstrap(labels[use], historical[use],
                historical_threshold[use], values, thresholds, samples)
            performance[name]["paired_ci95_training"] = bootstrap(labels[use], scores_original, thresholds,
                values, thresholds, samples)
        performance[name]["subgroups"] = {
            style: summarize(labels[use][styles[use] == style], values[styles[use] == style],
                             thresholds[styles[use] == style]) for style in np.unique(styles[use])}
    fields = ("id", "fold", "group", "audio_status", "threshold", "visual_label", "audio_label", "union_label")
    fields += tuple(f"{name}_{event}" for name in ("historical", *names)
                    for event in ("visual", "audio", "either"))
    with (args.output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(predictions)
    (args.output / "quality.json").write_text(json.dumps(performance, indent=2))
    print({name: [round(entry["metrics"][m]["auc"], 4) for m in ("visual", "audio", "either")]
           for name, entry in performance.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--int8", type=Path, required=True)
    parser.add_argument("--fp16", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--calibration-clips", type=int, default=24)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    configure_threads(args.threads)
    run(args)
