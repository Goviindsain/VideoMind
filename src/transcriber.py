"""Transcribe audio files with the OpenAI Whisper API."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from openai import OpenAI

from .config import TRANSCRIPT_DIR, Settings
from .youtube_loader import VideoInfo, split_audio


def _client(settings: Settings) -> OpenAI:
    return OpenAI(api_key=settings.openai_api_key)


def _transcribe_file(client: OpenAI, model: str, path: Path) -> str:
    with path.open("rb") as fh:
        response = client.audio.transcriptions.create(
            model=model,
            file=fh,
            response_format="text",
        )
    # When response_format="text" the SDK returns a plain string.
    return response if isinstance(response, str) else getattr(response, "text", "")


def transcribe(
    video: VideoInfo,
    settings: Settings,
    force: bool = False,
    progress: Optional[Iterable] = None,
) -> str:
    """Return the full transcript for a video, caching the result on disk.

    `progress` may be a callable invoked as progress(done, total) after each
    chunk so UIs can display a progress bar.
    """
    transcript_path = TRANSCRIPT_DIR / f"{video.video_id}.txt"
    if transcript_path.exists() and not force:
        return transcript_path.read_text(encoding="utf-8")

    client = _client(settings)
    chunks = split_audio(video.audio_path)
    parts: list[str] = []
    total = len(chunks)
    for i, chunk in enumerate(chunks, start=1):
        parts.append(_transcribe_file(client, settings.whisper_model, chunk))
        if callable(progress):
            progress(i, total)

    transcript = "\n".join(p.strip() for p in parts if p.strip())
    transcript_path.write_text(transcript, encoding="utf-8")
    return transcript
