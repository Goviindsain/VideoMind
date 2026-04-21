"""Build and load FAISS vector indexes over YouTube transcripts."""
from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import INDEX_DIR, Settings
from .youtube_loader import VideoInfo


def _index_path(video_id: str) -> Path:
    return INDEX_DIR / video_id


def _split(transcript: str, video: VideoInfo) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
    )
    metadatas = [{
        "video_id": video.video_id,
        "title": video.title,
        "uploader": video.uploader,
        "url": video.url,
    }]
    return splitter.create_documents([transcript], metadatas=metadatas)


def _embeddings(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )


def build_or_load_index(
    transcript: str,
    video: VideoInfo,
    settings: Settings,
    force: bool = False,
) -> FAISS:
    """Return a FAISS index for the given transcript, caching to disk."""
    path = _index_path(video.video_id)
    embeddings = _embeddings(settings)

    if path.exists() and not force:
        return FAISS.load_local(
            str(path), embeddings, allow_dangerous_deserialization=True
        )

    docs = _split(transcript, video)
    store = FAISS.from_documents(docs, embeddings)
    store.save_local(str(path))
    return store
