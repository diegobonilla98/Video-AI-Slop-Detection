"""Profile PE-AV with independently executed modalities and reduced inputs."""
import argparse
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import PeAudioVideoModel, PeAudioVideoProcessor

from experiment.benchmark_spark import manifest, summarize
from experiment.embed_external_aigvdet import ARCHIVE, clip_index, clip_windows
from experiment.embed_pe_av import MODEL_CACHE, REVISION, SAMPLE_RATE, decode_windows, save_npz
from experiment.embed_spark_students import RESEARCH, audio_status
from experiment.inspect_dataset import SHORTS

REVISIONS = {"pe-large": REVISION, "pe-small": "dd050762bb9704ae9cd996ca45532a98f81d817e",
             "pe-base": "1c4c329b78d80a18d860ebfb05daebff4bc44518"}


def load(name, device, dtype):
    config = dict(revision=REVISIONS[name], cache_dir=MODEL_CACHE, local_files_only=True)
    checkpoint = "facebook/" + name.replace("pe-", "pe-av-")
    processor = PeAudioVideoProcessor.from_pretrained(checkpoint, **config)
    model = PeAudioVideoModel.from_pretrained(checkpoint, dtype=dtype,
        device_map={"": str(device)}, attn_implementation="sdpa", **config).eval()
    return model, processor


def crop(wave, seconds):
    if wave is None or not wave.size:
        return np.zeros(1920, dtype=np.float32)
    count = min(wave.size, int(seconds * SAMPLE_RATE))
    start = (wave.size - count) // 2
    return wave[start:start + count]


def indices(count, frames):
    return np.minimum(((np.arange(frames) + .5) * count / frames).astype(int), count - 1)


def pack(frames, wave, processor, device, dtype, native):
    video = processor.video_processor(videos=frames, do_sample_frames=False,
                                       do_resize=not native, return_tensors="pt").to(device)
    sound = (processor.feature_extractor(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(device)
             if wave is not None else {})
    return (video["pixel_values_videos"].to(dtype), video.get("padding_mask_videos"),
            sound["input_values"].to(dtype) if sound else None, sound.get("padding_mask"))


def encode(windows, model, processor, device, dtype, frames, seconds, native, video_cache=None,
           audio_cache=None):
    status = audio_status(windows)
    video_cache = {} if video_cache is None else video_cache
    audio_cache = {} if audio_cache is None else audio_cache
    timings = {"preprocess": 0., "encoder": 0.}
    vectors = []
    for idx, (pixels, wave) in enumerate(windows):
        select = pixels[indices(len(pixels), frames)]
        audio = crop(wave, seconds) if status == "scored" else None
        video_key = (idx, frames)
        audio_key = (idx, seconds)
        if video_key not in video_cache or (audio is not None and audio_key not in audio_cache):
            start = time.perf_counter()
            vt, vm, at, am = pack(select, audio, processor, device, dtype, native)
            torch.cuda.synchronize()
            timings["preprocess"] += (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            encoder = model.audio_video_encoder.embedder
            if video_key not in video_cache:
                vector = model.video_model.video_head(encoder.video_encoder(
                    vt, padding_mask_videos=vm).pooler_output)
                video_cache[video_key] = normalize(vector.float(), dim=-1)[0].cpu().numpy()
            if audio is not None and audio_key not in audio_cache:
                vector = model.audio_model.audio_head(encoder.audio_encoder(
                    at, padding_mask=am).pooler_output)
                audio_cache[audio_key] = normalize(vector.float(), dim=-1)[0].cpu().numpy()
            timings["encoder"] += (time.perf_counter() - start) * 1000
        values = {"video": video_cache[video_key]}
        if audio is not None:
            values["audio"] = audio_cache[audio_key]
        vectors.append(values)
    return ({key: np.stack([vec[key] for vec in vectors]) for key in vectors[0]},
            status, timings)


def specifications(name):
    if name == "pe-large":
        return {"pe-large-split8": (8, 3.), "pe-large-4f": (4, 3.), "pe-large-2f": (2, 3.),
                "pe-large-1f": (1, 3.), "pe-large-shortaudio": (8, 1.5)}
    return {name + "-4f": (4, 3.), name + "-2f": (2, 3.)}


@torch.inference_mode()
def run(args):
    device = torch.device("cuda")
    dtype = torch.float16 if args.fp16 else torch.bfloat16
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    dirs = specifications(args.name)
    if args.variant:
        dirs = {key: dirs[key] for key in args.variant}
    if args.size != 336:
        dirs = {f"{key}-{args.size}px": value for key, value in dirs.items()}
    if args.fp16:
        dirs = {key + "-fp16": value for key, value in dirs.items()}
    for key in dirs:
        (dest / key).mkdir(exist_ok=True)
    m = manifest(dest.parent / "manifest.json")
    ids = m["all"] if args.corpus else m["sample"]
    clock = time.perf_counter
    started = clock()
    model, processor = load(args.name, device, dtype)
    torch.cuda.synchronize()
    load_ms = (clock() - started) * 1000
    embedder = model.audio_video_encoder.embedder
    if args.size != 336:
        embedder.video_encoder.embedder.vision_model.timm_model.set_input_size(img_size=(args.size, args.size))
    used = (embedder.video_encoder, embedder.audio_encoder, model.video_model.video_head, model.audio_model.audio_head)
    weight_bytes = sum(p.numel() * p.element_size() for module in used for p in module.parameters())

    def local(clip, count, positions=None):
        start = clock()
        windows = decode_windows(SHORTS / (clip + ".mp4"), frames_per_window=count, allow_missing_audio=True,
                                 frame_size=args.size, video_threads=args.video_threads, video_thread_type="FRAME",
                                 frame_positions=positions)
        return windows, (clock() - start) * 1000

    if args.corpus:
        count = max(frames for frames, _ in dirs.values())
        for i, clip in enumerate(ids[:args.limit], 1):
            pending = {key: spec for key, spec in dirs.items() if not (dest / key / (clip + ".npz")).exists()}
            if not pending:
                continue
            windows, decode = local(clip, count)
            vc, ac = {}, {}
            for key, (frames, seconds) in pending.items():
                vectors, status, times = encode(windows, model, processor, device, dtype, frames, seconds,
                                                args.size != 336, vc, ac)
                save_npz(dest / key / (clip + ".npz"), **vectors, audio_status=status)
            if i % 25 == 0:
                print(f"{args.name} {i}/{len(ids)}", flush=True)
        if args.external:
            with ZipFile(ARCHIVE) as archive:
                for key in dirs:
                    (dest / key / "external").mkdir(exist_ok=True)
                for (label, clip), members in sorted(clip_index(archive).items()):
                    filename = f"{label}__{clip}.npz"
                    pending = {key: spec for key, spec in dirs.items()
                               if not (dest / key / "external" / filename).exists()}
                    if not pending:
                        continue
                    windows = clip_windows(archive, members, frames_per_window=count)
                    if args.size != 336:
                        import cv2
                        windows = [(np.stack([cv2.resize(f, (args.size, args.size)) for f in px]), None)
                                   for px, _ in windows]
                    vc = {}
                    for key, (frames, seconds) in pending.items():
                        vectors, _, _ = encode(windows, model, processor, device, dtype, frames, seconds,
                                                args.size != 336, vc)
                        save_npz(dest / key / "external" / filename, **vectors, label=int(label == "1_fake"))
    else:
        full_count = max(frames for frames, _ in specifications(args.name).values())
        for key, (frames, seconds) in dirs.items():
            positions = (indices(full_count, frames) + .5) / full_count
            observations = []
            for clip in [ids[0], *ids[:args.limit]]:
                start = clock()
                windows, decode = local(clip, frames, positions)
                vectors, status, times = encode(windows, model, processor, device, dtype, frames, seconds, args.size != 336)
                observations.append({"id": clip, "ingest": 0., "decode": decode, "scoring": 0.,
                                     **times, "total": (clock() - start) * 1000})
            data = summarize(observations[1:], load_ms, load_ms + observations[0]["total"], True)
            data.update(encoder_weight_bytes=weight_bytes, checkpoint_revision=REVISIONS[args.name],
                        dtype=str(dtype), warm_rows=observations[1:], frames_per_excerpt=frames,
                        audio_seconds=seconds, resolution=args.size, video_threads=args.video_threads,
                        note="Original model loaded, size is weights exercised by split path. Scoring excluded.")
            (dest / key / "benchmark.json").write_text(json.dumps(data, indent=2))
            print(key, json.dumps(data["warm_ms"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESEARCH / "pe")
    parser.add_argument("--name", choices=REVISIONS, required=True)
    parser.add_argument("--variant", nargs="+")
    parser.add_argument("--size", type=int, default=336)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--video-threads", type=int, default=4)
    parser.add_argument("--corpus", action="store_true")
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run(parser.parse_args())
