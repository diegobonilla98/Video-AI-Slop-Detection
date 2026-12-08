import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from experiment.inspect_dataset import RESULTS, SHORTS, read_rows
from video_sources import download_youtube


WORKERS = 4
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def has_decodable_audio(path):
    if not path.is_file():
        return False
    result = subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", "-xerror", "-i", str(path),
         "-map", "0:a:0", "-f", "null", "-"],
        capture_output=True, timeout=100,
    )
    return result.returncode == 0


def download(row):
    filename = row["id"] + ".mp4"
    destination = SHORTS / filename
    try:
        if has_decodable_audio(destination):
            return row["id"], "verified"
        with TemporaryDirectory(prefix="shorts-download-", dir=SHORTS) as directory:
            from_path = SHORTS / directory / filename
            download_youtube(row["id"], from_path)
            if not has_decodable_audio(from_path):
                return row["id"], "audio check failed"
            from_path.replace(destination)
        return row["id"], "verified"
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        return row["id"], str(exc)


def main():
    SHORTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    rows = read_rows()
    report = RESULTS / "download_status.csv"
    with report.open("w", newline="", encoding="utf-8") as file, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        writer = csv.writer(file)
        writer.writerow(["id", "status"])
        failed = 0
        for index, (video_id, status) in enumerate(pool.map(download, rows), start=1):
            writer.writerow([video_id, status])
            failed += status != "verified"
            print(f"{index}/{len(rows)} | {video_id} | {status}", flush=True)
    if failed:
        raise SystemExit(f"{failed} videos could not be verified. See {report}")


if __name__ == "__main__":
    main()
