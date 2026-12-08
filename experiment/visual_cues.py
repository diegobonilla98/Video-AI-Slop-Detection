import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from experiment.embed_pe_av import decode_windows, save_npz
from experiment.inspect_dataset import RESULTS, SHORTS, read_rows


CUES_DIR = RESULTS / "visual_cues_v2"
cv2.setNumThreads(1)


def spread(values):
    return np.percentile(values, [25, 50, 75])


def frame_cues(gray):
    low = cv2.GaussianBlur(gray, (0, 0), 1.0)
    residual = np.abs(gray - low)
    edge = np.abs(cv2.Laplacian(low, cv2.CV_32F))
    local_contrast = np.sqrt(np.maximum(cv2.blur(gray ** 2, (9, 9)) - cv2.blur(gray, (9, 9)) ** 2, 0))
    return np.r_[spread(residual), spread(edge), spread(local_contrast),
                 np.mean(residual > .04), np.mean(local_contrast < .01)]


def motion_cues(first, second, grid_x, grid_y):
    forward = cv2.calcOpticalFlowFarneback(first, second, None, .5, 3, 15, 3, 5, 1.2, 0)
    backward = cv2.calcOpticalFlowFarneback(second, first, None, .5, 3, 15, 3, 5, 1.2, 0)
    map_x, map_y = grid_x + forward[..., 0], grid_y + forward[..., 1]
    core = ((map_x > 2) & (map_x < first.shape[1] - 3) & (map_y > 2) & (map_y < first.shape[0] - 3))
    if not np.any(core):
        core[:] = True
    motion = np.linalg.norm(forward, axis=-1)[core]
    returned = cv2.remap(backward, map_x, map_y, cv2.INTER_LINEAR)
    inconsistency = np.linalg.norm(forward + returned, axis=-1)[core] / (1 + motion)
    warped = cv2.remap(second, map_x, map_y, cv2.INTER_LINEAR)
    photometric = np.abs(first.astype(np.float32) - warped)[core] / 255
    divergence = np.gradient(forward[..., 0], axis=1) + np.gradient(forward[..., 1], axis=0)
    return np.r_[spread(motion), spread(inconsistency), spread(photometric),
                 spread(np.abs(divergence)[core]), np.mean(motion < .15)]


def describe(windows):
    spatial, temporal = [], []
    grid_x, grid_y = np.meshgrid(np.arange(128, dtype=np.float32), np.arange(128, dtype=np.float32))
    for frames, _ in windows:
        gray = [cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (128, 128),
                           interpolation=cv2.INTER_AREA) for frame in frames]
        spatial.extend(frame_cues(frame.astype(np.float32) / 255) for frame in gray)
        temporal.extend(motion_cues(a, b, grid_x, grid_y) for a, b in zip(gray, gray[1:]))
    features = np.concatenate([
        np.percentile(spatial, [25, 50, 75], axis=0).ravel(),
        np.percentile(temporal, [25, 50, 75], axis=0).ravel(),
    ])
    if not np.isfinite(features).all():
        raise ValueError("Non-finite visual cues")
    return features


def extract(path):
    CUES_DIR.mkdir(exist_ok=True, parents=True)
    target = CUES_DIR / (path.stem + ".npz")
    if not target.is_file():
        save_npz(target, cues=describe(decode_windows(path, include_audio=False)))
    return path.stem


def main():
    paths = [SHORTS / (row["id"] + ".mp4") for row in read_rows()]
    with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        for index, name in enumerate(pool.map(extract, paths), start=1):
            if index % 20 == 0 or index == len(paths):
                print(f"{index}/{len(paths)} | {name}", flush=True)


if __name__ == "__main__":
    main()
