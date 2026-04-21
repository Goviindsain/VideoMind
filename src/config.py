"""Runtime configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
AUDIO_DIR = DATA_DIR / "audio"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
INDEX_DIR = DATA_DIR / "indexes"

for _d in (DATA_DIR, AUDIO_DIR, TRANSCRIPT_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Whisper API hard limit per request (bytes).
WHISPER_MAX_BYTES = 25 * 1024 * 1024


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    chat_model: str
    embedding_model: str
    whisper_model: str

    @staticmethod
    def load() -> "Settings":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in."
            )
        return Settings(
            openai_api_key=api_key,
            chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            whisper_model=os.getenv("WHISPER_MODEL", "whisper-1"),
        )
