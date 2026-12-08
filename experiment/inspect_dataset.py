import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import av
import cv2
import numpy as np
import requests


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset slop shorts - Sheet1.csv"
SHORTS = ROOT / "shorts"
RESULTS = ROOT / "results"
CREATOR_OVERRIDES = {"GdYPYi3r7cA": "https://www.youtube.com/@xengineeringxe"}


def read_rows():
    with DATASET.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return [
        dict(row, id=urlparse(row["url"].strip()).path.split("/")[-1])
        for row in rows
    ]


def duration_seconds(container):
    stream = container.streams.video[0]
    if stream.duration is not None:
        return float(stream.duration * stream.time_base)
    return container.duration / av.time_base


def sample_frames(path, fractions):
    images = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        duration = duration_seconds(container)
        origin = float((stream.start_time or 0) * stream.time_base)
        for fraction in fractions:
            target = origin + duration * fraction
            container.seek(int(target / stream.time_base), stream=stream, backward=True)
            selected = None
            for frame in container.decode(stream):
                selected = frame
                if frame.time is not None and frame.time >= target:
                    break
            if selected is None:
                raise ValueError(f"No frame at {target:.2f} seconds in {path.name}")
            images.append(selected.reformat(width=160, height=160, format="rgb24").to_ndarray())
    return images


def frame_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def metadata(row):
    watch = f'https://www.youtube.com/watch?v={row["id"]}'
    creator = ""
    for _ in range(2):
        try:
            response = requests.get(
                "https://www.youtube.com/oembed", params={"url": watch, "format": "json"},
                timeout=12,
            )
            if response.ok:
                creator = response.json().get("author_url", "").rstrip("/").lower()
                break
            if response.status_code in {401, 403, 404}:
                break
        except requests.RequestException:
            continue
    path = SHORTS / (row["id"] + ".mp4")
    frames = sample_frames(path, np.linspace(0.08, 0.92, 12))
    return {
        "id": row["id"],
        "creator": creator or CREATOR_OVERRIDES.get(row["id"], ""),
        "hashes": [frame_hash(frame) for frame in frames],
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, record in enumerate(pool.map(metadata, read_rows()), start=1):
            records.append(record)
            if index % 25 == 0:
                print(f"Metadata {index}", flush=True)
    destination = RESULTS / "metadata.json"
    destination.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Creator known for {sum(bool(record['creator']) for record in records)}/{len(records)}")


if __name__ == "__main__":
    main()
