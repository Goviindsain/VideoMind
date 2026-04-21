"""Download YouTube audio and split it into Whisper-sized chunks."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

from yt_dlp import YoutubeDL

from .config import AUDIO_DIR, WHISPER_MAX_BYTES


_URL_ID_RE = re.compile(
    r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})"
)


@dataclass(frozen=True)
class VideoInfo:
    video_id: str
    title: str
    uploader: str
    duration: int
    url: str
    audio_path: Path


def video_key(url: str) -> str:
    """Stable identifier for caching; uses YouTube ID if present, else URL hash."""
    match = _URL_ID_RE.search(url)
    if match:
        return match.group(1)
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def download_audio(url: str) -> VideoInfo:
    """Download the best available audio track as an .m4a file.

    The download is cached per-video; re-running is a no-op if the file exists.
    """
    key = video_key(url)
    out_template = str(AUDIO_DIR / f"{key}.%(ext)s")
    expected_path = AUDIO_DIR / f"{key}.m4a"

    ydl_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": out_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "overwrites": False,
    }

    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=not expected_path.exists())

    # yt-dlp may choose a different extension; resolve whatever landed on disk.
    if not expected_path.exists():
        candidates = sorted(AUDIO_DIR.glob(f"{key}.*"))
        if not candidates:
            raise RuntimeError(f"Failed to download audio for {url}")
        expected_path = candidates[0]

    return VideoInfo(
        video_id=key,
        title=info.get("title", "Unknown title"),
        uploader=info.get("uploader", "Unknown uploader"),
        duration=int(info.get("duration") or 0),
        url=url,
        audio_path=expected_path,
    )


def split_audio(audio_path: Path, max_bytes: int = WHISPER_MAX_BYTES) -> List[Path]:
    """Split an audio file into chunks small enough for the Whisper API.

    Uses pydub (which shells out to ffmpeg) to cut by duration proportional to
    the file size. Returns a list that includes the original file when it is
    already under the limit.
    """
    size = audio_path.stat().st_size
    if size <= max_bytes:
        return [audio_path]

    # Lazy import so pydub/ffmpeg is only required when actually chunking.
    from pydub import AudioSegment

    audio = AudioSegment.from_file(audio_path)
    total_ms = len(audio)
    # Aim for ~90% of the hard limit to leave headroom for container overhead.
    target_ratio = (max_bytes * 0.9) / size
    chunk_ms = max(60_000, int(total_ms * target_ratio))
    num_chunks = (total_ms + chunk_ms - 1) // chunk_ms

    out_dir = audio_path.parent / f"{audio_path.stem}_chunks"
    out_dir.mkdir(exist_ok=True)

    chunks: List[Path] = []
    for i in range(num_chunks):
        start = i * chunk_ms
        end = min(total_ms, start + chunk_ms)
        chunk_path = out_dir / f"{audio_path.stem}_{i:03d}.mp3"
        if not chunk_path.exists():
            audio[start:end].export(
                chunk_path, format="mp3", bitrate="64k"
            )
        chunks.append(chunk_path)
    return chunks
