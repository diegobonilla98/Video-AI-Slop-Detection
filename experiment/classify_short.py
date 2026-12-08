import json
from pathlib import Path

import numpy as np
import torch

from experiment.embed_pe_av import REVISION, decode_windows, encode_video_windows, load_encoder
from experiment.evaluate_pe_av import unit
from experiment.inspect_dataset import RESULTS, SHORTS


VIDEO_PATH = SHORTS / "qYEEKhz7Cxw.mp4"
REVIEW_BORDERLINE = False


def prediction_for_score(score, review_band=None):
    label = int(score >= 0)
    if review_band is not None and abs(score) < review_band[label]:
        return "review"
    return ("human", "ai")[label]


@torch.inference_mode()
def analyze(path, review_borderline=False):
    bundle = json.loads((RESULTS / "linear_probes.json").read_text(encoding="utf-8"))
    if bundle["checkpoint_revision"] != REVISION:
        raise ValueError("The classifier and encoder use different checkpoint revisions")
    probe = bundle["models"][bundle["default"]]
    review_band = None
    if review_borderline:
        report = json.loads((RESULTS / "v2_triage.json").read_text(encoding="utf-8"))
        if report["checkpoint_revision"] != REVISION or report["probe"] != bundle["default"]:
            raise ValueError("The review thresholds belong to a different classifier")
        review_band = report["deployment_bounds_human_ai"]
    model, processor, device, dtype = load_encoder()
    windows = decode_windows(Path(path), include_audio=False)
    features = encode_video_windows(windows, model, processor, device, dtype)
    pooled = unit(features.mean(axis=0))
    weights = np.array(probe["weights"])
    score = float(pooled @ weights + probe["intercept"])
    excerpts = (unit(features) @ weights + probe["intercept"]).tolist()
    return {
        "video": str(path), "prediction": prediction_for_score(score, review_band),
        "decision_score": score, "excerpt_scores": excerpts,
    }


def classify(path, review_borderline=False):
    details = analyze(path, review_borderline=review_borderline)
    details.pop("excerpt_scores")
    return details


if __name__ == "__main__":
    print(json.dumps(classify(VIDEO_PATH, review_borderline=REVIEW_BORDERLINE), indent=2))
