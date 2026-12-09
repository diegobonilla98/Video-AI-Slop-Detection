"""Score an exported candidate on the fixed folds and on the external visual slice."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from experiment.embed_external_aigvdet import ARCHIVE, EXTERNAL_FEATURES, clip_index, clip_windows
from experiment.embed_spark_students import RESEARCH, FRAMES
from experiment.evaluate_spark import boot_samples, bootstrap, dataset, metric, summarize
from experiment.inspect_dataset import SHORTS
from experiment.spark_artifact import Detector, configure_threads, prepare_images, unit
from experiment.train_slop_probabilities import MODEL_PATH
from scipy.special import expit


def pooled_scores(detector, visual, audio):
    return detector.scores(unit(visual.mean(axis=0, keepdims=True)),
                           unit(audio.mean(axis=0, keepdims=True)) if audio is not None else None)[0]


def check_external_visual(detector, output, visual_indices):
    weights = json.loads(MODEL_PATH.read_text())
    reference = weights["probes"][0]
    b_ref, w_ref = weights["visual_calibration"]
    visual_cal = weights["calibration"][0]
    rows = []
    with ZipFile(ARCHIVE) as archive:
        for (domain, clip), members in sorted(clip_index(archive).items()):
            label = int(domain == "1_fake")
            key = f"{domain}__{clip}"
            windows = clip_windows(archive, members, frames_per_window=4)
            resized = np.stack([cv2.resize(frames[i], (224, 224))
                                for frames, _ in windows for i in visual_indices])
            frames = detector.vision(prepare_images(resized, detector.config))
            frames = unit(unit(frames.reshape(2, len(visual_indices), -1).mean(axis=1)).mean(axis=0))
            margin = float(detector.margins(frames, detector.config["visual_head"]))
            calibrated = detector.scores(frames[None, :])[0, 0]
            offset, slope = detector.config["calibration"][0]
            visual_audible = expit(offset + slope * margin)
            with np.load(EXTERNAL_FEATURES / (key + ".npz")) as stored:
                teacher_features = unit(stored["video"].mean(axis=0))
            ref_margin = teacher_features @ np.asarray(reference["weights"]) + reference["intercept"]
            teacher_audible = expit(visual_cal[0] + visual_cal[1] * ref_margin)
            rows.append((key, label, float(calibrated), float(expit(b_ref + w_ref * ref_margin)),
                         float(visual_audible), float(teacher_audible)))
    with (output / "external_visual.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("clip", "label", "candidate", "teacher", "candidate_audible", "teacher_audible"))
        writer.writerows(rows)
    y = np.array([row[1] for row in rows])
    return {"candidate": metric(y, np.array([row[2] for row in rows]), .5),
            "teacher": metric(y, np.array([row[3] for row in rows]), .5)}


@torch.inference_mode()
def run(args):
    args.output.mkdir(exist_ok=True, parents=True)
    records, labels, groups, folds, styles, historical, historical_thresholds = dataset()
    detector = Detector(args.artifact, args.device, args.threads)
    models = json.loads(args.models.read_text())
    cfg = detector.config.copy()
    visual_name, count = cfg["visual_encoder"].split("/")
    audio_name = cfg["audio_encoder"]
    rows = []
    for i, record in enumerate(records[:args.limit]):
        clip = record["id"]
        fold = int(folds[i])
        cfg_fold = models[str(fold)]
        detector.config.update(cfg_fold)
        path = SHORTS / (clip + ".mp4")
        windows, _ = detector.decode(path, args.video_threads)
        visual, audio, status, _, _ = detector.features(windows)
        with np.load(RESEARCH / "students" / visual_name / (clip + ".npz")) as stored:
            original_v = stored[count]
        with np.load(RESEARCH / "students" / audio_name / (clip + ".npz")) as stored:
            original_a = stored["sound"] if audio is not None else None
        original = pooled_scores(detector, original_v, original_a)
        deployed = pooled_scores(detector, visual, audio)
        rows.append((clip, groups[i], fold, styles[i], status, cfg_fold["flag_threshold"],
                     *labels[i], *original, *deployed))
        if (i + 1) % 50 == 0:
            print(f"Verified {i + 1}/{len(records)} clips", flush=True)
    detector.config = cfg
    cut = np.array([r[5] for r in rows])
    reference = np.array([r[9:12] for r in rows])
    score = np.array([r[12:] for r in rows])
    take = slice(len(rows))
    use = labels[take]
    abs_error = np.abs(score-reference)
    flags = score[:, 2] >= cut
    result = {
        "clip_count": len(rows),
        "export_runtime": cfg["runtime"],
        "metrics": summarize(use, score, cut),
        "locked_0775": metric(use[:, 2], score[:, 2], .775),
        "parity_max_abs": abs_error.max(axis=0).tolist(),
        "parity_p95_abs": np.percentile(abs_error, 95, axis=0).tolist(),
        "parity_union_flag_changes": int((flags != (reference[:, 2] >= cut)).sum()),
        "subgroups": {style: summarize(use[styles[take] == style], score[styles[take] == style],
                                        cut[styles[take] == style]) for style in np.unique(styles[take])}}
    if args.limit is None:
        sampling = boot_samples(groups, 1000)
        result["paired_ci95_historical"] = bootstrap(labels, historical, historical_thresholds, score, cut, sampling)
    if args.external:
        result["external_visual"] = check_external_visual(detector, args.output, FRAMES[count])
    fields = ("clip", "group", "outer_fold", "style", "audio_status", "threshold",
              "visual_label", "audio_label", "union_label", "training_visual", "training_audio",
              "training_either", "visual", "audio", "either")
    with (args.output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)
    (args.output / "quality.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--video-threads", type=int, default=4)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    configure_threads(args.threads)
    run(args)
