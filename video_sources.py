import ipaddress
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

import certifi
import imageio_ffmpeg
import urllib3


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
MAX_BYTES = 200 * 1024 * 1024
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
REDIRECTS = {301, 302, 303, 307, 308}
FORMATS = (
    "bv[ext=mp4][vcodec^=avc]+ba[ext=m4a]/b[ext=mp4]",
    "b[ext=mp4]",
)


def youtube_id(url):
    parsed = urlsplit(url)
    host = parsed.hostname
    if host not in YOUTUBE_HOSTS:
        return None
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in {None, 443}:
        raise ValueError("Use a public HTTPS YouTube URL.")
    parts = parsed.path.strip("/").split("/")
    if host == "youtu.be" and len(parts) == 1:
        candidate = parts[0]
    elif len(parts) == 2 and parts[0] in {"shorts", "embed"}:
        candidate = parts[1]
    elif parts == ["watch"]:
        candidate = parse_qs(parsed.query).get("v", [""])[0]
    else:
        candidate = ""
    if not VIDEO_ID.fullmatch(candidate):
        raise ValueError("Use a YouTube video or Shorts link.")
    return candidate


def public_endpoint(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Use a public HTTPS video link.")
    if parsed.port not in {None, 443} or any(ord(char) < 33 for char in url):
        raise ValueError("Use a public HTTPS video link on its standard port.")
    host = parsed.hostname.rstrip(".").encode("idna").decode("ascii")
    addresses = list(dict.fromkeys(
        ipaddress.ip_address(record[4][0])
        for record in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    ))
    if not addresses or any(
        not address.is_global or address.is_multicast or address.is_reserved
        or (address.version == 6 and (address.ipv4_mapped or address.sixtofour or address.teredo))
        for address in addresses
    ):
        raise ValueError("The URL must point to a public internet host.")
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    return host, sorted(addresses, key=lambda address: address.version), path


def connect_public(host, addresses, path):
    last_error = None
    for address in addresses:
        pool = urllib3.HTTPSConnectionPool(
            str(address), server_hostname=host, assert_hostname=host,
            cert_reqs="CERT_REQUIRED", ca_certs=certifi.where(),
            timeout=urllib3.Timeout(connect=5, read=10),
        )
        try:
            response = pool.request(
                "GET", path, headers={"Host": host, "Accept-Encoding": "identity"},
                redirect=False, retries=False, preload_content=False, assert_same_host=False,
            )
        except (urllib3.exceptions.HTTPError, OSError) as exc:
            last_error = exc
            pool.close()
        else:
            return pool, response
    raise ValueError("Could not reach the public video host.") from last_error


def download_direct(url, destination):
    deadline = time.monotonic() + 120
    for _ in range(5):
        host, addresses, path = public_endpoint(url)
        pool, response = connect_public(host, addresses, path)
        try:
            if response.status in REDIRECTS and response.headers.get("Location"):
                url = urljoin(url, response.headers["Location"])
                continue
            if response.status != 200:
                raise ValueError(f"The video host returned HTTP {response.status}.")
            kind = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
            if not (kind.startswith("video/") or kind in {"application/octet-stream", "application/mp4"}):
                raise ValueError("Use a direct link to a video file.")
            length = response.headers.get("Content-Length", "")
            if length.isdigit() and int(length) > MAX_BYTES:
                raise ValueError("The video is larger than 200 MiB.")
            byte_count = 0
            with destination.open("wb") as file:
                for chunk in response.stream(128 * 1024, decode_content=False):
                    byte_count += len(chunk)
                    if byte_count > MAX_BYTES:
                        raise ValueError("The video is larger than 200 MiB.")
                    if time.monotonic() > deadline:
                        raise ValueError("The video download timed out.")
                    file.write(chunk)
            return destination
        finally:
            response.close()
            pool.close()
    raise ValueError("The video link redirects too many times.")


def download_youtube(video_id, destination):
    if not VIDEO_ID.fullmatch(video_id):
        raise ValueError("Invalid YouTube video ID.")
    environment = os.environ.copy()
    if RUNTIME.is_dir():
        environment["PYTHONPATH"] = str(RUNTIME)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    url = f"https://www.youtube.com/watch?v={video_id}"
    for selector in FORMATS:
        try:
            subprocess.run(
                [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-update",
                 "--no-playlist", "--no-progress", "--no-mtime", "--socket-timeout", "18",
                 "--retries", "1", "--fragment-retries", "1", "--abort-on-unavailable-fragments",
                 "--max-filesize", str(MAX_BYTES), "--match-filter", "!is_live & duration <= 600",
                 "--ffmpeg-location", ffmpeg, "--merge-output-format", "mp4", "--format", selector,
                 "--output", str(destination), url],
                check=False, capture_output=True, timeout=100, env=environment,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("The YouTube download timed out.") from exc
        if destination.is_file() and destination.stat().st_size:
            if destination.stat().st_size > MAX_BYTES:
                raise ValueError("The video is larger than 200 MiB.")
            return destination
    raise ValueError("YouTube did not return a playable video under 10 minutes and 200 MiB.")


def fetch_video(url, directory):
    video_id = youtube_id(url)
    target = directory / "source.mp4"
    if video_id:
        return download_youtube(video_id, target)
    return download_direct(url, target)
