"""Streamlit UI for VideoMind: ask GPT questions about any YouTube video."""
from __future__ import annotations

import streamlit as st

from src.config import Settings
from src.qa import ask, build_qa_chain
from src.transcriber import transcribe
from src.vectorstore import build_or_load_index
from src.youtube_loader import VideoInfo, download_audio


st.set_page_config(page_title="VideoMind", page_icon="🎬", layout="wide")
st.title("🎬 VideoMind")
st.caption("Ask questions about any YouTube video — powered by Whisper, GPT and LangChain.")


def _load_settings() -> Settings | None:
    try:
        return Settings.load()
    except RuntimeError as exc:
        st.error(str(exc))
        return None


def _ingest(url: str, settings: Settings) -> tuple[VideoInfo, object]:
    with st.status("Processing video…", expanded=True) as status:
        st.write("📥 Downloading audio…")
        video = download_audio(url)
        st.write(f"**{video.title}** — {video.uploader}")

        progress = st.progress(0.0, text="🎙️ Transcribing with Whisper…")

        def on_chunk(done: int, total: int) -> None:
            progress.progress(done / total, text=f"🎙️ Transcribing chunk {done}/{total}")

        transcript = transcribe(video, settings, progress=on_chunk)
        progress.empty()

        st.write("🧠 Building semantic index…")
        store = build_or_load_index(transcript, video, settings)
        status.update(label="Ready to answer questions!", state="complete")
    return video, store


def _reset_chat() -> None:
    st.session_state.pop("messages", None)
    st.session_state.pop("chain", None)
    st.session_state.pop("video", None)


with st.sidebar:
    st.header("Video source")
    url = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=…",
        key="url_input",
    )
    load_clicked = st.button("Load video", type="primary", use_container_width=True)
    if st.button("Reset", use_container_width=True):
        _reset_chat()
        st.rerun()

    st.divider()
    st.markdown(
        "**How it works**\n"
        "1. yt-dlp downloads the audio track.\n"
        "2. OpenAI Whisper transcribes it.\n"
        "3. The transcript is embedded into FAISS.\n"
        "4. LangChain's RetrievalQA answers with GPT."
    )


settings = _load_settings()

if settings and load_clicked and url:
    try:
        video, store = _ingest(url, settings)
        st.session_state["video"] = video
        st.session_state["chain"] = build_qa_chain(store, settings)
        st.session_state["messages"] = []
    except Exception as exc:  # noqa: BLE001
        st.exception(exc)

video: VideoInfo | None = st.session_state.get("video")
chain = st.session_state.get("chain")

if video and chain:
    col1, col2 = st.columns([2, 3])
    with col1:
        st.subheader("Loaded video")
        st.markdown(f"**{video.title}**")
        st.markdown(f"_{video.uploader}_ • {video.duration // 60}:{video.duration % 60:02d}")
        st.video(video.url)
    with col2:
        st.subheader("Chat")
        messages = st.session_state.setdefault("messages", [])
        for msg in messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("Transcript excerpts"):
                        for i, src in enumerate(msg["sources"], start=1):
                            st.markdown(f"**Excerpt {i}**")
                            st.markdown(f"> {src}")

        if prompt := st.chat_input("Ask a question about the video…"):
            messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    answer = ask(chain, prompt)
                st.markdown(answer.text)
                excerpts = [d.page_content for d in answer.sources]
                if excerpts:
                    with st.expander("Transcript excerpts"):
                        for i, src in enumerate(excerpts, start=1):
                            st.markdown(f"**Excerpt {i}**")
                            st.markdown(f"> {src}")
            messages.append(
                {"role": "assistant", "content": answer.text, "sources": excerpts}
            )
else:
    st.info("Paste a YouTube URL in the sidebar and click **Load video** to get started.")
