"""Measure AST's input-token budget and options for removing complete layers."""
import argparse
import time

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import ASTFeatureExtractor, ASTModel

from experiment.embed_independent_modalities import AUDIO_MODEL, AUDIO_REVISION, checkpoint
from experiment.embed_pe_av import save_npz
from experiment.media_windows import audio_windows
from experiment.embed_spark_students import RESEARCH, audio_status
from experiment.inspect_dataset import SHORTS, read_rows
from scipy.signal import resample_poly


def load_ast(device, length, dtype=torch.float32, depth=12):
    path = checkpoint(AUDIO_MODEL, AUDIO_REVISION)
    model = ASTModel.from_pretrained(path, dtype=dtype, attn_implementation="sdpa").eval().to(device)
    extractor = ASTFeatureExtractor.from_pretrained(path)
    config = model.config
    patch = config.patch_size
    f = (config.num_mel_bins - patch) // config.frequency_stride + 1
    original = (config.max_length - patch) // config.time_stride + 1
    shortened = (length - patch) // config.time_stride + 1
    if length != config.max_length:
        positions = model.embeddings.position_embeddings.detach()
        grid = positions[:, 2:].view(1, f, original, config.hidden_size)
        positions = torch.cat((positions[:, :2], grid[:, :, :shortened].reshape(1, -1, config.hidden_size)), dim=1)
        model.embeddings.position_embeddings = torch.nn.Parameter(positions)
    extractor.max_length = length
    model.layers = torch.nn.ModuleList(list(model.layers)[:depth])
    return model, extractor


def audio_inputs(windows, extractor):
    samples = [resample_poly(wave, 1, 3) if wave is not None and len(wave) > 1600
               else np.zeros(16000, dtype=np.float32) for _, wave in windows]
    return extractor(samples, sampling_rate=16000, return_tensors="pt")["input_values"]


def depths_for(model, inputs, depths):
    states = model.embeddings(inputs)
    outputs = {}
    for i, layer in enumerate(model.layers, start=1):
        states = layer(states)
        if i in depths:
            outputs[i] = normalize(model.layernorm(states)[:, :2].float().mean(dim=1), dim=-1).cpu().numpy()
    return outputs


@torch.inference_mode()
def run(args):
    targets = RESEARCH / "students"
    model, extractor = load_ast(args.device, args.length, torch.float32 if args.fp32 else torch.bfloat16)
    directories = {d: targets / f"ast-{args.length}t-{d}l" for d in args.depth}
    for path in directories.values():
        path.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    dtype = next(model.parameters()).dtype
    for i, row in enumerate(read_rows()[:args.limit], 1):
        clip = row["id"] + ".npz"
        if all((path / clip).exists() for path in directories.values()):
            continue
        windows = audio_windows(SHORTS / (row["id"] + ".mp4"))
        inputs = audio_inputs(windows, extractor).to(device=args.device, dtype=dtype)
        outputs = depths_for(model, inputs, set(args.depth))
        status = audio_status(windows)
        for depth, features in outputs.items():
            save_npz(directories[depth] / clip, sound=features, audio_status=status)
        if i % 25 == 0:
            print(f"{i} clips, {(time.monotonic() - started)/i:.2f} s/clip", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=320)
    parser.add_argument("--depth", type=int, nargs="+", default=(4, 6, 8, 10, 12))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fp32", action="store_true")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run(parser.parse_args())
