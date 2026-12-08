import json
from pathlib import Path

import numpy as np
import torch

from experiment.embed_pe_av import REVISION, decode_windows, encode_video_windows, encode_windows, load_encoder
from experiment.evaluate_pe_av import unit
from experiment.inspect_dataset import SHORTS
from experiment.train_slop_probabilities import MODEL_PATH, predict


VIDEO_PATH = SHORTS / "YnrvBy0loug.mp4"
SILENCE_PEAK = 1e-4


@torch.inference_mode()
def analyze(path):
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if model["checkpoint_revision"] != REVISION:
        raise ValueError("The classifier and encoder use different checkpoint revisions.")
    windows = decode_windows(Path(path), allow_missing_audio=True)
    no_track = all(wave is None for _, wave in windows)
    audible = any(wave is not None and wave.size and np.max(np.abs(wave)) >= SILENCE_PEAK
                  for _, wave in windows)
    encoder, processor, device, dtype = load_encoder()
    if audible:
        padded = [(frames, wave if wave is not None and wave.size else np.zeros(1920, dtype=np.float32))
                  for frames, wave in windows]
        encoded = encode_windows(padded, encoder, processor, device, dtype)
        features = [unit(encoded[mode].mean(axis=0))[None, :] for mode in ("video", "audio")]
    else:
        video = encode_video_windows(windows, encoder, processor, device, dtype)
        features = [unit(video.mean(axis=0))[None, :], np.zeros((1, len(model["probes"][1]["weights"])))]
    probabilities, _ = predict(features, model, np.array([not audible]))
    visual, audio, either = map(float, probabilities[0])
    threshold = model["flag_threshold"]
    return {
        "video": str(path),
        "visual_probability": visual,
        "audio_probability": audio if audible or no_track else None,
        "either_probability": either,
        "audio_status": "scored" if audible else ("no_track" if no_track else "silent_excerpts"),
        "flagged": either >= threshold,
        "flag_threshold": threshold,
    }


def classify(path):
    return analyze(path)


if __name__ == "__main__":
    print(json.dumps(classify(VIDEO_PATH), indent=2))
