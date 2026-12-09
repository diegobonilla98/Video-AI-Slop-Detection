"""Generate frozen compact branch embeddings on the Shorts and AIGVDet slice."""
import argparse
import contextlib
import os
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F

from experiment.embed_external_aigvdet import ARCHIVE, clip_index, clip_windows
from experiment.embed_independent_modalities import AUDIO_MODEL, AUDIO_REVISION, checkpoint
from experiment.embed_pe_av import decode_windows, save_npz
from experiment.inspect_dataset import ROOT, SHORTS, read_rows

RESEARCH = ROOT / "results" / "spark_research"
EFFICIENT_AT = RESEARCH / "EfficientAT"
VISION = ("mobileclip", "mobilenet", "dinov2", "pe-core-t", "pe-core-s")
AUDIO = ("mn04_as", "mn10_as", "audio_cues")
FRAMES = {"4f": [0, 1, 2, 3], "2f": [0, 3], "1f": [1]}
CLIP_REVISIONS = {
    "mobileclip": ("MobileCLIP2-S0", "timm/MobileCLIP2-S0-OpenCLIP", "095906d28bf54d7584dc411e8ffe448f34289e05"),
    "pe-core-t": ("PE-Core-T-16-384", "timm/PE-Core-T-16-384", "7fe539ed578ac49a1c2b4f946e4b0747704c825a"),
    "pe-core-s": ("PE-Core-S-16-384", "timm/PE-Core-S-16-384", "3249a38eb1c432ec19231c6fe1774acb6a4e4efe"),
}
SILENCE_PEAK = 1e-4


class FrameEncoder(nn.Module):
    def __init__(self, encoder, size, mean, std):
        super().__init__()
        self.encoder = encoder
        self.size = size
        self.register_buffer("mean", torch.tensor(mean).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).reshape(1, 3, 1, 1))

    def forward(self, frames):
        pixels = frames.permute(0, 3, 1, 2).float() / 255.
        pixels = F.interpolate(pixels, (self.size, self.size), mode="bilinear",
                               align_corners=False, antialias=True)
        return F.normalize(self.encoder((pixels - self.mean) / self.std).float(), dim=-1)


class SoundEncoder(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.features = features

    def forward(self, mel):
        return F.normalize(self.features(mel).mean(dim=(2, 3)).float(), dim=-1)


def load_vision(name):
    if name in CLIP_REVISIONS:
        import open_clip
        from huggingface_hub import hf_hub_download

        model_name, repo, revision = CLIP_REVISIONS[name]
        weights = hf_hub_download(repo, "open_clip_model.safetensors", revision=revision)
        clip = open_clip.create_model(model_name, pretrained=weights)
        tag = "dfndr2b" if name == "mobileclip" else "meta"
        config = open_clip.get_model_preprocess_cfg(clip)
        pretrained_config = open_clip.get_pretrained_cfg(model_name, tag)
        config.update({key: pretrained_config[key] for key in ("mean", "std") if key in pretrained_config})
        size = config["size"]
        if name != "mobileclip":
            size = 224
            clip.visual.trunk.set_input_size(img_size=(size, size))
        return FrameEncoder(clip.visual, size if isinstance(size, int) else size[0],
                            config["mean"], config["std"]).eval()
    import timm
    model_name = {"mobilenet": "mobilenetv4_conv_small.e1200_r224_in1k",
                  "dinov2": "vit_small_patch14_dinov2.lvd142m"}[name]
    options = {"img_size": 224} if name == "dinov2" else {}
    encoder = timm.create_model(model_name, pretrained=True, num_classes=0, **options)
    config = timm.data.resolve_model_data_config(encoder)
    return FrameEncoder(encoder, 224, config["mean"], config["std"]).eval()


def load_efficient(name):
    sys.path.insert(0, str(EFFICIENT_AT))
    try:
        # Upstream helper reads its class names relative to the project root on import.
        with contextlib.chdir(EFFICIENT_AT):
            from helpers.utils import NAME_TO_WIDTH
            from models.mn.model import get_model
            from models.preprocess import AugmentMelSTFT

            model = get_model(width_mult=NAME_TO_WIDTH(name), pretrained_name=name)
            mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320)
    finally:
        sys.path.remove(str(EFFICIENT_AT))
    return SoundEncoder(model.features).eval(), mel.eval()


def fixed_waveforms(windows, rate):
    waveforms = []
    for _, wave in windows:
        values = resample_poly(wave, rate // 16000, 3) if wave is not None and wave.size else np.empty(0)
        fixed = np.zeros(3 * rate, dtype=np.float32)
        fixed[:min(values.size, fixed.size)] = values[:fixed.size]
        waveforms.append(fixed)
    return torch.from_numpy(np.stack(waveforms))


def sound_cues(waveforms):
    """Spectral, dynamics and periodicity statistics per excerpt."""
    chunks = waveforms.unfold(-1, 512, 160)
    spectrum = torch.fft.rfft(chunks * torch.hann_window(512, device=chunks.device))
    power = spectrum.abs().square().clamp_min(1e-12)
    total = power.sum(dim=-1, keepdim=True)
    norm = power / total
    axis = torch.linspace(0, 1, power.shape[-1], device=power.device)
    centroid = (norm * axis).sum(-1)
    spread = (norm * (axis - centroid.unsqueeze(-1)).square()).sum(-1).sqrt()
    flatness = power.log().mean(-1).exp() / power.mean(-1)
    rolloff = (norm.cumsum(-1) < .85).float().mean(-1)
    bands = torch.stack([x.sum(-1) for x in torch.tensor_split(norm[..., :256], 16, dim=-1)], -1)
    rms = chunks.square().mean(-1).clamp_min(1e-12).log()
    crossings = ((chunks[..., :-1] >= 0) != (chunks[..., 1:] >= 0)).float().mean(-1)
    autocorr = torch.fft.irfft(power)[..., 25:228].amax(-1) / (power.mean(-1) + 1e-9)
    flux = F.pad((norm[:, 1:] - norm[:, :-1]).abs().sum(-1), (1, 0))
    measures = torch.cat((torch.stack((centroid, spread, flatness, rolloff, rms, crossings,
                                       autocorr, flux), -1), bands.clamp_min(1e-10).log()), -1)
    active = rms > torch.maximum(rms.amax(-1, keepdims=True) - 5, torch.full_like(rms, -18.))
    weight = active.float().unsqueeze(-1)
    count = weight.sum(dim=1).clamp_min(1)
    mean = (weight * measures).sum(dim=1) / count
    std = ((weight * (measures - mean.unsqueeze(1)).square()).sum(dim=1) / count).sqrt()
    delta = (measures[:, 1:] - measures[:, :-1]).abs()
    delta_mean = (weight[:, 1:] * delta).sum(dim=1) / count
    return torch.cat((mean, std, delta_mean, weight.mean(dim=1)), -1).nan_to_num()


def visual_tables(frames):
    return {key: F.normalize(frames[:, indexes].mean(dim=1), dim=-1).cpu().numpy()
            for key, indexes in FRAMES.items()}


def audio_status(windows):
    if all(wave is None for _, wave in windows):
        return "no_track"
    if any(wave is not None and wave.size and np.max(np.abs(wave)) >= SILENCE_PEAK
           for _, wave in windows):
        return "scored"
    return "silent_excerpts"


@torch.inference_mode()
def extract(args):
    device = torch.device(args.device)
    vision = {key: load_vision(key).to(device) for key in args.vision}
    audio = {key: load_efficient(key) for key in args.audio if key not in ("audio_cues", "ast")}
    audio = {key: (model.to(device), mel.to(device)) for key, (model, mel) in audio.items()}
    if "ast" in args.audio:
        from transformers import ASTFeatureExtractor, ASTModel
        snapshot = checkpoint(AUDIO_MODEL, AUDIO_REVISION)
        ast = ASTModel.from_pretrained(snapshot, attn_implementation="sdpa").eval().to(device)
        ast_processor = ASTFeatureExtractor.from_pretrained(snapshot)
    for model in (*vision.values(), *(m for m, _ in audio.values())):
        print(type(model).__name__, sum(p.numel() * p.element_size() for p in model.parameters()), flush=True)
    targets = args.output
    for name in (*args.vision, *args.audio):
        (targets / name).mkdir(parents=True, exist_ok=True)
        (targets / name / "external").mkdir(exist_ok=True)

    def visuals(windows, names, filename, external=False, label=None):
        data = np.concatenate([frames for frames, _ in windows])
        inputs = torch.from_numpy(data).to(device)
        for name in names:
            frames = vision[name](inputs).reshape(len(windows), len(windows[0][0]), -1)
            path = targets / name
            if external:
                path /= "external"
            output = visual_tables(frames)
            save_npz(path / filename, **output, **({"label": label} if external else {}))

    started = time.monotonic()
    rows = read_rows()
    for i, row in enumerate(rows[:args.limit], 1):
        filename = row["id"] + ".npz"
        want_vision = [key for key in vision if not (targets / key / filename).exists()]
        want_audio = [key for key in args.audio if not (targets / key / filename).exists()]
        if not (want_vision or want_audio):
            continue
        windows = decode_windows(SHORTS / (row["id"] + ".mp4"), include_audio=bool(want_audio),
                                 allow_missing_audio=True, frames_per_window=4, frame_size=224,
                                 video_threads=4, video_thread_type="FRAME")
        if want_vision:
            visuals(windows, want_vision, filename)
        if want_audio:
            status = audio_status(windows)
            waveform = fixed_waveforms(windows, 32000).to(device) if audio else None
            for name in want_audio:
                if name == "audio_cues":
                    result = sound_cues(fixed_waveforms(windows, 16000).to(device))
                elif name == "ast":
                    wave = fixed_waveforms(windows, 16000).numpy()
                    values = ast_processor(wave, sampling_rate=16000, return_tensors="pt")["input_values"]
                    result = F.normalize(ast(input_values=values.to(device)).pooler_output.float(), dim=-1)
                else:
                    model, mel = audio[name]
                    result = model(mel(waveform).unsqueeze(1))
                save_npz(targets / name / filename, sound=result.cpu().numpy(), audio_status=status)
        if i % 25 == 0:
            print(f"{i}/{len(rows)} clips, {(time.monotonic() - started)/i:.2f} s/clip", flush=True)
    if args.external:
        with ZipFile(ARCHIVE) as archive:
            for (label, clip), members in sorted(clip_index(archive).items()):
                filename = f"{label}__{clip}.npz"
                names = [name for name in vision if not (targets / name / "external" / filename).exists()]
                if names:
                    windows = clip_windows(archive, members, frames_per_window=4)
                    # Match the Shorts branch's aspect ratio and decode size.
                    import cv2
                    windows = [(np.stack([cv2.resize(frame, (224, 224)) for frame in frames]), None)
                               for frames, _ in windows]
                    visuals(windows, names, filename, external=True, label=int(label == "1_fake"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=RESEARCH / "students")
    parser.add_argument("--vision", choices=VISION, nargs="*", default=VISION)
    parser.add_argument("--audio", choices=(*AUDIO, "ast"), nargs="*", default=AUDIO)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    extract(args)
