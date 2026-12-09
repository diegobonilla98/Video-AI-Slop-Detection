"""Decode local video excerpts and mono waveforms for offline scoring."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import av
import imageio_ffmpeg
import numpy as np


WINDOW_SECONDS = 3.0
FRAMES_PER_WINDOW = 8
WINDOW_CENTERS = (0.25, 0.75)
SAMPLE_RATE = 48000
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def duration_seconds(container):
    stream = container.streams.video[0]
    if stream.duration is not None:
        return float(stream.duration * stream.time_base)
    return container.duration / av.time_base


def decode_audio(path, start, length):
    audio = subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-ss", str(start), "-i", str(path),
         "-t", str(length), "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True, check=True, timeout=30,
    )
    return np.frombuffer(audio.stdout, dtype="<f4").copy()


def audio_windows(path):
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        if not container.streams.audio:
            return [(None, None)] * len(WINDOW_CENTERS)
        duration = duration_seconds(container)
    length = min(WINDOW_SECONDS, duration)
    starts = [min(max(duration * center - length / 2, 0), duration - length) for center in WINDOW_CENTERS]
    return [(None, decode_audio(path, start, length)) for start in starts]


def decode_windows(path, include_audio=True, allow_missing_audio=False, frames_per_window=FRAMES_PER_WINDOW,
                   with_timing=False, *, frame_size=336, video_threads=2, video_thread_type=None,
                   frame_positions=None, parallel_audio=False, seek_to_first_frame=False):
    fractions = ((np.arange(frames_per_window) + .5) / frames_per_window
                 if frame_positions is None else np.asarray(frame_positions))
    windows = []
    timing = []
    workers = ThreadPoolExecutor(max_workers=len(WINDOW_CENTERS)) if parallel_audio else nullcontext()
    with workers as pool, av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = video_threads
        if video_thread_type is not None:
            stream.thread_type = video_thread_type
        duration = duration_seconds(container)
        origin = float((stream.start_time or 0) * stream.time_base)
        length = min(WINDOW_SECONDS, duration)
        starts = [min(max(duration * center - length / 2, 0), duration - length) for center in WINDOW_CENTERS]
        need_audio = include_audio and (bool(container.streams.audio) or not allow_missing_audio)
        pending = [pool.submit(decode_audio, path, start, length) for start in starts] if pool and need_audio else []
        for index, start in enumerate(starts):
            ticks = origin + start + length * fractions
            seek = ticks[0] if seek_to_first_frame else origin + start
            container.seek(int(seek / stream.time_base), stream=stream, backward=True)
            frames = []
            pixels = None
            for frame in container.decode(stream):
                if frame.time is None or frame.time < ticks[len(frames)]:
                    continue
                pixels = frame.reformat(width=frame_size, height=frame_size, format="rgb24").to_ndarray()
                while len(frames) < len(ticks) and frame.time >= ticks[len(frames)]:
                    frames.append(pixels)
                if len(frames) == len(ticks):
                    break
            if pixels is None:
                raise ValueError(f"No video frames in {path}")
            frames.extend([pixels] * (len(ticks) - len(frames)))
            waveform = None
            if need_audio:
                waveform = pending[index].result() if pending else decode_audio(path, start, length)
                if waveform.size == 0 and not allow_missing_audio:
                    raise ValueError(f"No audio samples in {path}")
            windows.append((np.stack(frames), waveform))
            timing.append((start, start + length))
    return (windows, timing) if with_timing else windows
