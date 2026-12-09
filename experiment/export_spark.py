"""Export and check the compact detector with FP32, FP16, or CPU INT8 branches."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiment.embed_spark_students import RESEARCH, FRAMES, load_efficient, load_vision
from experiment.evaluate_spark import dataset
from experiment.inspect_dataset import SHORTS
from experiment.media_windows import decode_windows
from experiment.spark_artifact import audio_status, prepare_audio, prepare_images


class VisionGraph(nn.Module):
    def __init__(self, encoder, half=False):
        super().__init__()
        self.encoder = encoder.half() if half else encoder
        self.half_input = half

    def forward(self, tensor):
        if self.half_input:
            tensor = tensor.half()
        return F.normalize(self.encoder(tensor).float(), dim=-1)


class AudioGraph(nn.Module):
    def __init__(self, encoder, half=False):
        super().__init__()
        self.encoder = encoder.half() if half else encoder
        self.half_input = half

    def forward(self, tensor):
        return self.encoder(tensor.half() if self.half_input else tensor).float()


class Mel(nn.Module):
    def __init__(self, original):
        super().__init__()
        from torchaudio.compliance.kaldi import get_mel_banks

        basis, _ = get_mel_banks(original.n_mels, original.n_fft, original.sr,
                                 original.fmin, original.fmax, 100., -500., 1.)
        self.register_buffer("basis", F.pad(basis, (0, 1)))
        self.register_buffer("window", original.window.detach().clone())
        self.register_buffer("preemphasis", original.preemphasis_coefficient.detach().clone())
        self.n_fft = original.n_fft
        self.hop = original.hopsize
        self.length = original.win_length

    def forward(self, samples):
        emphasized = F.conv1d(samples.unsqueeze(1), self.preemphasis).squeeze(1)
        stft = torch.stft(emphasized, self.n_fft, hop_length=self.hop, win_length=self.length,
                          window=self.window, return_complex=True)
        power = stft.real.square() + stft.imag.square()
        return ((self.basis @ power + 1e-5).log() + 4.5).unsqueeze(1) / 5.


def write_script(model, example, path):
    with torch.inference_mode():
        script = torch.jit.trace(model.eval(), example, check_trace=False)
        # Preserve parameter mapping so the FP16 graph can be loaded on the GPU.
        script.save(str(path))


def write_onnx(model, example, path):
    torch.onnx.export(model.eval(), (example,), str(path), dynamo=False,
                      opset_version=18, input_names=["input"], output_names=["embedding"],
                      dynamic_axes={"input": {0: "instances"}, "embedding": {0: "instances"}})


def calibration_data(config, mel, fold, count):
    rows, labels, groups, folds, styles, _, _ = dataset()
    # Diverse training-only examples, with one clip per creator group.
    candidates = sorted(np.flatnonzero(folds != fold),
                        key=lambda i: hashlib.sha256(rows[i]["id"].encode()).hexdigest())
    chosen = []
    used_groups = set()
    for i in candidates:
        if groups[i] in used_groups:
            continue
        chosen.append(int(i))
        used_groups.add(groups[i])
        if len(chosen) == count:
            break
    visuals, audios = [], []
    for i in chosen:
        windows = decode_windows(SHORTS / (rows[i]["id"] + ".mp4"), allow_missing_audio=True,
                                 frame_size=224, video_threads=4, video_thread_type="FRAME",
                                 frame_positions=config["frame_positions"])
        visuals.append(prepare_images(np.concatenate([frames for frames, _ in windows]), config))
        if audio_status(windows) == "scored":
            audios.append(prepare_audio(windows, mel))
    return visuals, audios, [rows[i]["id"] for i in chosen]


def quantize(source, target, values, activation="uint8"):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)

    class Inputs(CalibrationDataReader):
        def __init__(self):
            self.rewind()

        def get_next(self):
            return next(self.values, None)

        def rewind(self):
            self.values = iter({"input": v} for v in values)

    quantize_static(source, target, Inputs(), quant_format=QuantFormat.QDQ,
                    activation_type={"uint8": QuantType.QUInt8, "int8": QuantType.QInt8}[activation],
                    weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"], per_channel=True,
                    calibrate_method=CalibrationMethod.MinMax)


@torch.inference_mode()
def run(args):
    config = json.loads(args.model.read_text())
    visual_name, count = config["visual_encoder"].split("/")
    audio_name = config["audio_encoder"]
    visual = load_vision(visual_name)
    sound, original_mel = load_efficient(audio_name)
    mel = Mel(original_mel).eval()
    config.update(frame_positions=[(idx + .5)/4 for idx in FRAMES[count]], image_size=visual.size,
                  image_mean=visual.mean.flatten().tolist(), image_std=visual.std.flatten().tolist(),
                  visual_file="visual.onnx" if args.runtime in ("int8", "onnx") else "visual.pt",
                  audio_file="audio.onnx" if args.runtime in ("int8", "onnx") else "audio.pt",
                  runtime=args.runtime, parallel_audio=args.parallel_audio,
                  seek_to_first_frame=args.seek_to_first_frame)
    destination = args.output
    destination.mkdir(exist_ok=True, parents=True)
    sound_batch = torch.zeros(2, 96000)
    torch.testing.assert_close(mel(sound_batch), original_mel(sound_batch).unsqueeze(1), atol=1e-5, rtol=1e-5)
    vision_example = torch.zeros(2 * len(FRAMES[count]), 3, visual.size, visual.size)
    audio_example = mel(sound_batch)
    write_script(mel, sound_batch, destination / "mel.pt")
    visual_encoder = visual.encoder
    if args.fuse_vision:
        from timm.utils import reparameterize_model

        visual_encoder = reparameterize_model(visual_encoder)
        example = torch.rand_like(vision_example)
        eager = F.normalize(visual.encoder(example), dim=-1)
        fused = F.normalize(visual_encoder(example), dim=-1)
        torch.testing.assert_close(eager, fused, atol=1e-4, rtol=2e-3)
    config["fused_visual"] = args.fuse_vision
    vision_model = VisionGraph(visual_encoder, args.runtime == "fp16")
    sound_model = AudioGraph(sound, args.runtime == "fp16")
    if args.runtime in ("onnx", "int8"):
        dense = destination if args.runtime == "onnx" else args.dense
        dense.mkdir(exist_ok=True, parents=True)
        if not (dense / "visual.onnx").exists():
            write_onnx(vision_model, vision_example, dense / "visual.onnx")
            write_onnx(sound_model, audio_example, dense / "audio.onnx")
        if args.runtime == "int8":
            image_batch, audio_batch, ids = calibration_data(config, mel, args.fold, args.calibration_clips)
            quantize(dense / "visual.onnx", destination / "visual.onnx", image_batch, args.activation)
            quantize(dense / "audio.onnx", destination / "audio.onnx", audio_batch, args.activation)
            config.update(quantized_calibration_ids=ids, quantized_outer_fold=args.fold,
                          quantized_activation=args.activation)
    else:
        device = "cuda" if args.runtime == "fp16" else "cpu"
        write_script(vision_model.to(device), vision_example.to(device), destination / "visual.pt")
        write_script(sound_model.to(device), audio_example.to(device), destination / "audio.pt")
    (destination / "model.json").write_text(json.dumps(config, separators=(",", ":")))
    for name in ("media_windows.py", "spark_artifact.py"):
        shutil.copy2(Path(__file__).with_name(name), destination / ("run.py" if name == "spark_artifact.py" else name))
    print("Exported", destination, sum(p.stat().st_size for p in destination.iterdir() if p.is_file()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", choices=("fp32", "fp16", "onnx", "int8"), default="onnx")
    parser.add_argument("--dense", type=Path, default=RESEARCH / "export_dense")
    parser.add_argument("--parallel-audio", action="store_true")
    parser.add_argument("--seek-to-first-frame", action="store_true")
    parser.add_argument("--fuse-vision", action="store_true")
    parser.add_argument("--activation", choices=("uint8", "int8"), default="uint8")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--calibration-clips", type=int, default=24)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run(parser.parse_args())
