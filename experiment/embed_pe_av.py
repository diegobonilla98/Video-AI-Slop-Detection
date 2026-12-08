import os
import subprocess
import time
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

import av
import imageio_ffmpeg
import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import PeAudioVideoModel, PeAudioVideoProcessor

from experiment.inspect_dataset import RESULTS, ROOT, SHORTS, duration_seconds, read_rows


CHECKPOINT = "facebook/pe-av-large"
REVISION = "0d24878d4107d64bef49e53602fc34ce6f94f6d8"
MODEL_CACHE = ROOT / ".model-cache"
WINDOW_SECONDS = 3.0
FRAMES_PER_WINDOW = 8
WINDOW_CENTERS = (0.25, 0.75)
SAMPLE_RATE = 48000
FEATURE_DIR = RESULTS / "pe_av_large_2x3s_8frames"
TEXT_FEATURES = FEATURE_DIR / "text.npz"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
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


def decode_windows(path, include_audio=True, allow_missing_audio=False, frames_per_window=FRAMES_PER_WINDOW,
                   with_timing=False):
    windows = []
    timing = []
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        duration = duration_seconds(container)
        origin = float((stream.start_time or 0) * stream.time_base)
        length = min(WINDOW_SECONDS, duration)
        for center in WINDOW_CENTERS:
            start = min(max(duration * center - length / 2, 0.0), duration - length)
            ticks = origin + start + length * (np.arange(frames_per_window) + .5) / frames_per_window
            container.seek(int((origin + start) / stream.time_base), stream=stream, backward=True)
            frames = []
            pixels = None
            for frame in container.decode(stream):
                if frame.time is None or frame.time < ticks[len(frames)]:
                    continue
                pixels = frame.reformat(width=336, height=336, format="rgb24").to_ndarray()
                while len(frames) < len(ticks) and frame.time >= ticks[len(frames)]:
                    frames.append(pixels)
                if len(frames) == len(ticks):
                    break
            if pixels is None:
                raise ValueError(f"No video frames in {path}")
            frames.extend([pixels] * (len(ticks) - len(frames)))
            waveform = None
            if include_audio and (container.streams.audio or not allow_missing_audio):
                audio = subprocess.run(
                    [FFMPEG, "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-ss", str(start), "-i", str(path),
                     "-t", str(length), "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
                     "-f", "f32le", "-"],
                    capture_output=True, check=True, timeout=30,
                )
                waveform = np.frombuffer(audio.stdout, dtype="<f4").copy()
                if waveform.size == 0 and not allow_missing_audio:
                    raise ValueError(f"No audio samples in {path}")
            windows.append((np.stack(frames), waveform))
            timing.append((start, start + length))
    return (windows, timing) if with_timing else windows


@lru_cache(maxsize=1)
def load_encoder():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    processor = PeAudioVideoProcessor.from_pretrained(
        CHECKPOINT, revision=REVISION, cache_dir=MODEL_CACHE, local_files_only=True,
    )
    model = PeAudioVideoModel.from_pretrained(
        CHECKPOINT, revision=REVISION, cache_dir=MODEL_CACHE, local_files_only=True,
        dtype=dtype, device_map={"": str(device)}, attn_implementation="sdpa",
    ).eval()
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
