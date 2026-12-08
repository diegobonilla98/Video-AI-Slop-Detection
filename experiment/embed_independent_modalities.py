import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from scipy.signal import resample_poly
from torch.nn.functional import normalize
from transformers import ASTFeatureExtractor, ASTModel, VideoMAEConfig, VideoMAEImageProcessor, VideoMAEModel

from experiment.embed_external_aigvdet import ARCHIVE, clip_index, clip_windows
from experiment.embed_pe_av import MODEL_CACHE, SAMPLE_RATE, decode_windows, save_npz
from experiment.inspect_dataset import RESULTS, SHORTS, read_rows


VIDEO_MODEL = "MCG-NJU/videomae-base"
VIDEO_REVISION = "dc740ceda42fce44faed2ea03c6d447db72f6af9"
AUDIO_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
AUDIO_REVISION = "f826b80d28226b62986cc218e5cec390b1096902"
VIDEO_FRAMES = 16
AUDIO_RATE = 16000
FEATURES = RESULTS / "independent_modality_features" / "frozen"
EXTERNAL_FEATURES = FEATURES / "external"
INCLUDE_EXTERNAL = True


def checkpoint(name, revision):
    return snapshot_download(name, revision=revision, cache_dir=MODEL_CACHE, max_workers=1,
                             allow_patterns=["*.json", "model.safetensors"])


def load_models(device, dtype):
    video = checkpoint(VIDEO_MODEL, VIDEO_REVISION)
    audio = checkpoint(AUDIO_MODEL, AUDIO_REVISION)
    config = VideoMAEConfig.from_pretrained(video, attn_implementation="sdpa")
    visual = VideoMAEModel(config)
    weights = {
        key.removeprefix("videomae."): value
        for key, value in load_file(f"{video}/model.safetensors").items()
        if key.startswith("videomae.")
    }
    for index in range(config.num_hidden_layers):
        prefix = f"encoder.layer.{index}.attention.attention."
        query = weights.pop(prefix + "q_bias")
        weights[prefix + "query.bias"] = query
        weights[prefix + "key.bias"] = torch.zeros_like(query)
        weights[prefix + "value.bias"] = weights.pop(prefix + "v_bias")
    visual.load_state_dict(weights, strict=True)
    visual = visual.eval().to(device=device, dtype=dtype)
    sound = ASTModel.from_pretrained(audio, dtype=dtype, attn_implementation="sdpa").eval().to(device)
    return visual, VideoMAEImageProcessor.from_pretrained(video), sound, ASTFeatureExtractor.from_pretrained(audio)


def transform_video(windows, model, processor, device, dtype):
    inputs = processor([list(frames) for frames, _ in windows], return_tensors="pt")
    states = model(pixel_values=inputs["pixel_values"].to(device=device, dtype=dtype)).last_hidden_state
    return normalize(states.float().mean(dim=1), dim=-1).cpu().numpy()


def transform_audio(windows, model, processor, device, dtype):
    samples = [resample_poly(wave, AUDIO_RATE, SAMPLE_RATE) for _, wave in windows]
    inputs = processor(samples, sampling_rate=AUDIO_RATE, return_tensors="pt")
    states = model(input_values=inputs["input_values"].to(device=device, dtype=dtype)).pooler_output
    return normalize(states.float(), dim=-1).cpu().numpy()


@torch.inference_mode()
def main():
    FEATURES.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    visual, visual_processor, sound, sound_processor = load_models(device, dtype)
    paths = [SHORTS / (row["id"] + ".mp4") for row in read_rows()]
    pending = [path for path in paths if not (FEATURES / (path.stem + ".npz")).is_file()]
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(decode_windows, pending[0], frames_per_window=VIDEO_FRAMES) if pending else None
        for index, path in enumerate(pending, start=1):
            windows = future.result()
            if index < len(pending):
                future = pool.submit(decode_windows, pending[index], frames_per_window=VIDEO_FRAMES)
            video = transform_video(windows, visual, visual_processor, device, dtype)
            audio = transform_audio(windows, sound, sound_processor, device, dtype)
            if not np.isfinite(video).all() or not np.isfinite(audio).all():
                raise ValueError(f"Nonfinite embedding from {path}")
            save_npz(FEATURES / (path.stem + ".npz"), video=video, audio=audio)
            if index <= 2 or index % 20 == 0 or index == len(pending):
                print(f"Shorts {index}/{len(pending)} | {(time.monotonic()-started)/index:.2f} s/clip", flush=True)
    if INCLUDE_EXTERNAL and ARCHIVE.is_file():
        EXTERNAL_FEATURES.mkdir(exist_ok=True)
        with ZipFile(ARCHIVE) as archive:
            for index, (key, members) in enumerate(sorted(clip_index(archive).items()), start=1):
                target = EXTERNAL_FEATURES / ("__".join(key) + ".npz")
                if not target.is_file():
                    windows = clip_windows(archive, members, frames_per_window=VIDEO_FRAMES)
                    video = transform_video(windows, visual, visual_processor, device, dtype)
                    save_npz(target, video=video, label=int(key[0] == "1_fake"))
                if index % 20 == 0:
                    print(f"External visual check {index}/100", flush=True)


if __name__ == "__main__":
    main()
