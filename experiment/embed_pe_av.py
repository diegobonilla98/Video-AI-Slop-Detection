import os
import time
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import try_to_load_from_cache
from torch.nn.functional import normalize
from transformers import PeAudioVideoModel, PeAudioVideoProcessor

from experiment.inspect_dataset import RESULTS, SHORTS, read_rows
from experiment.media_windows import (FFMPEG, FRAMES_PER_WINDOW, SAMPLE_RATE, WINDOW_CENTERS,
                                      WINDOW_SECONDS, decode_windows)
from experiment.model_hub import MODEL_CACHE, REFERENCE_FILES, REFERENCE_FOLDER, download_checkpoint


CHECKPOINT = "facebook/pe-av-large"
REVISION = "0d24878d4107d64bef49e53602fc34ce6f94f6d8"
FEATURE_DIR = RESULTS / "pe_av_large_2x3s_8frames"
TEXT_FEATURES = FEATURE_DIR / "text.npz"
PROMPTS = {
    "video": (
        "a short video with human-made visuals",
        "footage or animation created by a human",
        "a video whose pictures were filmed or drawn by people",
        "a short video with AI-generated visuals",
        "footage or animation created by generative AI",
        "a video whose pictures were synthesized by an AI video generator",
    ),
    "audio": (
        "a video soundtrack made with human voices or conventional sound recordings",
        "a human-recorded voice or sound on a short video soundtrack",
        "a short video soundtrack produced by humans",
        "a video soundtrack made with AI-generated voices or synthetic sound",
        "an AI-generated voice or sound on a short video soundtrack",
        "a short video soundtrack produced by generative AI",
    ),
    "joint": (
        "a short video with human-made visuals",
        "footage or animation created by a human",
        "a video whose pictures were filmed or drawn by people",
        "a short video with AI-generated visuals",
        "footage or animation created by generative AI",
        "a video whose pictures were synthesized by an AI video generator",
    ),
}


def reference_checkpoint():
    cached = try_to_load_from_cache(CHECKPOINT, "model.safetensors", revision=REVISION, cache_dir=MODEL_CACHE)
    if isinstance(cached, str):
        folder = Path(cached).parent
        if all((folder / filename).is_file() for filename in REFERENCE_FILES):
            return folder
    return download_checkpoint(REFERENCE_FOLDER, REFERENCE_FILES)


@lru_cache(maxsize=1)
def load_encoder():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    checkpoint = reference_checkpoint()
    processor = PeAudioVideoProcessor.from_pretrained(checkpoint, local_files_only=True)
    try:
        model = PeAudioVideoModel.from_pretrained(
            checkpoint, local_files_only=True,
            dtype=dtype, device_map={"": str(device)}, attn_implementation="sdpa",
        ).eval()
    except OSError as exc:
        raise ValueError(f"Could not load PE-AV Large: {exc}") from exc
    return model, processor, device, dtype


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.savez(file, **arrays)
    os.replace(temporary, path)


def encode_text(model, processor, device):
    features = {}
    heads = {
        "audio": model.audio_model.text_audio_head,
        "video": model.video_model.text_video_head,
        "joint": model.text_audio_video_head,
    }
    for key, head in heads.items():
        tokens = processor.tokenizer(list(PROMPTS[key]), padding=True, return_tensors="pt").to(device)
        encoded = model.text_model(**tokens, output_hidden_states=True, return_dict=True)
        feature = head(encoded.hidden_states[-1][:, 0])
        features[key] = normalize(feature.float(), dim=-1).cpu().numpy()
    return features


def encode_windows(windows, model, processor, device, dtype):
    features = {"audio": [], "video": [], "joint": []}
    for frames, waveform in windows:
        video = processor.video_processor(
            videos=frames, do_sample_frames=False, return_tensors="pt",
        ).to(device)
        audio = processor.feature_extractor(
            waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt",
        ).to(device)
        embeddings = model.get_audio_video_embeds(
            audio["input_values"].to(dtype),
            video["pixel_values_videos"].to(dtype),
            audio.get("padding_mask"),
            video.get("padding_mask_videos"),
            return_audio_embeds=True,
            return_video_embeds=True,
        )
        for key, embedding in zip(features, (
            embeddings.audio_embeds, embeddings.video_embeds, embeddings.audio_video_embeds,
        )):
            vector = normalize(embedding.float(), dim=-1)[0].cpu().numpy()
            if not np.isfinite(vector).all() or np.linalg.norm(vector) < .99:
                raise ValueError(f"Invalid PE-AV embedding for {key}")
            features[key].append(vector)
    return {key: np.stack(vectors) for key, vectors in features.items()}


def encode_video_windows(windows, model, processor, device, dtype):
    features = []
    for frames, _ in windows:
        video = processor.video_processor(
            videos=frames, do_sample_frames=False, return_tensors="pt",
        ).to(device)
        outputs = model.audio_video_encoder.embedder.video_encoder(
            video["pixel_values_videos"].to(dtype),
            padding_mask_videos=video.get("padding_mask_videos"),
        )
        projected = model.video_model.video_head(outputs.pooler_output)
        features.append(normalize(projected.float(), dim=-1)[0].cpu().numpy())
    return np.stack(features)


@torch.inference_mode()
def main():
    FEATURE_DIR.mkdir(exist_ok=True, parents=True)
    rows = read_rows()
    paths = [SHORTS / (row["id"] + ".mp4") for row in rows]
    pending = [path for path in paths if not (FEATURE_DIR / (path.stem + ".npz")).exists()]
    if not pending and TEXT_FEATURES.is_file():
        print(f"All {len(paths)} files already embedded", flush=True)
        return
    model, processor, device, dtype = load_encoder()
    print(f"PE-AV on {device}, {dtype}; {len(pending)} Shorts pending", flush=True)
    if not TEXT_FEATURES.is_file():
        save_npz(TEXT_FEATURES, **encode_text(model, processor, device))
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(decode_windows, pending[0]) if pending else None
        for index, path in enumerate(pending):
            windows = future.result()
            next_index = index + 1
            if next_index < len(pending):
                future = pool.submit(decode_windows, pending[next_index])
            embeddings = encode_windows(windows, model, processor, device, dtype)
            save_npz(FEATURE_DIR / (path.stem + ".npz"), **embeddings)
            if next_index <= 3 or next_index % 10 == 0 or next_index == len(pending):
                elapsed = time.monotonic() - started
                print(f"{next_index}/{len(pending)} | {path.stem} | {elapsed / next_index:.2f} s/Short", flush=True)


if __name__ == "__main__":
    main()
