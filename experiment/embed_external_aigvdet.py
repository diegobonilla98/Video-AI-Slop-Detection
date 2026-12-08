from collections import defaultdict
from pathlib import PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from experiment.embed_pe_av import FRAMES_PER_WINDOW, WINDOW_CENTERS, encode_video_windows, load_encoder, save_npz
from experiment.inspect_dataset import RESULTS
from experiment.visual_cues import describe


ARCHIVE = RESULTS / "external_aigvdet" / "val" / "moonvalley_vos2_original_crop.zip"
EXTERNAL_FEATURES = RESULTS / "external_aigvdet" / "features"
FRACTION_PER_WINDOW = .75


def clip_index(dataset):
    clips = defaultdict(list)
    for name in dataset.namelist():
        path = PurePosixPath(name)
        if path.suffix.lower() != ".jpg":
            continue
        clip, frame = path.stem.rsplit("_", 1)
        clips[(path.parent.name, clip)].append((int(frame), name))
    if len(clips) != 100 or any(len(frames) != 95 for frames in clips.values()):
        raise ValueError("Unexpected validation archive structure")
    return clips


def clip_windows(dataset, members, frames_per_window=FRAMES_PER_WINDOW):
    members = sorted(members)
    windows = []
    for center in WINDOW_CENTERS:
        start = min(max(center - FRACTION_PER_WINDOW / 2, 0), 1 - FRACTION_PER_WINDOW)
        positions = start + FRACTION_PER_WINDOW * (np.arange(frames_per_window) + .5) / frames_per_window
        frames = []
        for position in positions:
            _, name = members[min(int(position * len(members)), len(members) - 1)]
            image = cv2.imdecode(np.frombuffer(dataset.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unable to decode {name}")
            resized = cv2.resize(image, (336, 336), interpolation=cv2.INTER_LINEAR)
            frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        windows.append((np.stack(frames), None))
    return windows


@torch.inference_mode()
def main():
    EXTERNAL_FEATURES.mkdir(exist_ok=True, parents=True)
    with ZipFile(ARCHIVE) as dataset:
        clips = clip_index(dataset)
        pending = [
            (key, members, EXTERNAL_FEATURES / ("__".join(key) + ".npz"))
            for key, members in sorted(clips.items())
            if not (EXTERNAL_FEATURES / ("__".join(key) + ".npz")).is_file()
        ]
        if not pending:
            print("External features already complete", flush=True)
            return
        model, processor, device, dtype = load_encoder()
        for index, (key, members, output) in enumerate(pending, start=1):
            windows = clip_windows(dataset, members)
            video = encode_video_windows(windows, model, processor, device, dtype)
            save_npz(output, video=video, cues=describe(windows), label=int(key[0] == "1_fake"))
            if index % 10 == 0 or index == len(pending):
                print(f"External features {index}/{len(pending)}", flush=True)


if __name__ == "__main__":
    main()
