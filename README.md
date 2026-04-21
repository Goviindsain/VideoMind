# 🎬 VideoMind

**Ask GPT anything about any YouTube video.**

VideoMind is a Streamlit app that turns a YouTube URL into a searchable,
chat-able knowledge base. It downloads the audio, transcribes it with OpenAI
Whisper, embeds the transcript into a FAISS vector store, and answers your
questions with GPT — grounded in the exact passages from the video.

![VideoMind screenshot](docs/videoMind.png)

---

## ✨ Features

- 🔗 **Paste-a-URL workflow** — works with regular videos, Shorts, and `youtu.be` links.
- 🎙️ **Whisper transcription** — high-quality speech-to-text, with automatic
  chunking for videos larger than the 25 MB API limit.
- 🧠 **Semantic retrieval** — transcripts are split, embedded with
  `text-embedding-3-small`, and indexed in FAISS.
- 💬 **Grounded chat** — answers cite the exact transcript excerpts used, and
  the prompt forces the model to say "I don't know" when the transcript
  doesn't cover the question.
- 💾 **Full caching** — audio, transcripts, and FAISS indexes are all cached
  by video ID, so re-loading a video is instant and free.
- 🎨 **Polished UI** — embedded video player, progress indicators, chat
  history, and per-message source excerpts.

---

## 🏗️ Architecture

```
┌─────────────┐   yt-dlp     ┌─────────────┐   Whisper    ┌──────────────┐
│ YouTube URL │ ───────────▶ │  Audio file │ ───────────▶ │  Transcript  │
└─────────────┘              └─────────────┘              └──────┬───────┘
                                                                 │
                                          RecursiveCharacterSplitter
                                                                 ▼
┌──────────────┐   ChatOpenAI   ┌────────────┐   retriever   ┌────────┐
│    Answer    │ ◀───────────── │   Prompt   │ ◀──────────── │ FAISS  │
│  + sources   │                │  (stuff)   │               │ index  │
└──────────────┘                └────────────┘               └────────┘
```

Every stage is a separate, cacheable module under `src/`:

| File | Responsibility |
|---|---|
| `src/config.py` | Load `.env`, manage data/audio/transcript/index directories |
| `src/youtube_loader.py` | Download audio with yt-dlp, chunk if > 25 MB |
| `src/transcriber.py` | Call Whisper API per chunk and concatenate |
| `src/vectorstore.py` | Split transcript + build/load FAISS index |
| `src/qa.py` | LCEL-style retrieval QA over `ChatOpenAI` |
| `app.py` | Streamlit UI with sidebar, chat, and sources expander |

---

## 📦 Project structure

```
VideoMind/
├── app.py                    # Streamlit entry point
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── docs/
│   └── videoMind.png         # Screenshot used in this README
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── youtube_loader.py
│   ├── transcriber.py
│   ├── vectorstore.py
│   └── qa.py
└── data/                     # Created at runtime (gitignored)
    ├── audio/                #   Downloaded .m4a / chunked .mp3 files
    ├── transcripts/          #   Plain-text transcripts per video
    └── indexes/              #   FAISS indexes per video
```

---

## 🔧 Prerequisites

1. **Python 3.10+** (tested on 3.13).
2. **ffmpeg** on your `PATH` — required by yt-dlp and pydub.
   - Windows: `winget install Gyan.FFmpeg`
   - macOS: `brew install ffmpeg`
   - Linux (Debian/Ubuntu): `sudo apt install ffmpeg`
   - Verify: `ffmpeg -version`
3. **An OpenAI API key with billing enabled.**
   A ChatGPT Plus subscription does **not** include API credits — you need a
   paid balance at
   [platform.openai.com/settings/organization/billing](https://platform.openai.com/settings/organization/billing/overview).
   A $5 top-up is more than enough for testing.

---

## 🚀 Setup

```powershell
# 1. Clone or download this project, then cd into it
cd VideoMind

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Configure your API key
copy .env.example .env              # Windows
# cp .env.example .env              # macOS / Linux
# Then open .env and paste your OPENAI_API_KEY
```

### Environment variables (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI secret key |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat model for answering |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model for retrieval |
| `WHISPER_MODEL` | `whisper-1` | Speech-to-text model |

---

## ▶️ Running the app

```powershell
streamlit run app.py
```

The app opens at <http://localhost:8501>.

1. Paste a YouTube URL in the sidebar and click **Load video**.
2. Wait for the three-stage progress: **download → transcribe → index**.
3. Ask questions in the chat. Expand **Transcript excerpts** under any answer
   to see exactly which parts of the video were used.
4. Click **Reset** in the sidebar to start over with a different video.

---

## 🔍 How the pipeline works

### 1. Audio download (`youtube_loader.py`)

- Uses `yt-dlp` with format preference `bestaudio[ext=m4a]/bestaudio/best`.
- Cached under `data/audio/<video_id>.m4a`. Re-running on the same URL is a
  no-op.
- `video_key()` extracts the 11-character YouTube ID from standard, short,
  embed, and Shorts URLs; falls back to a SHA-1 of the URL otherwise.

### 2. Chunking for Whisper's 25 MB limit

If the downloaded audio exceeds 25 MB, `split_audio()` uses **pydub** (backed
by ffmpeg) to slice it into roughly equal chunks sized to about 90 % of the
limit, re-encoded as 64 kbps MP3 for extra headroom. Chunks live in
`data/audio/<video_id>_chunks/`.

### 3. Transcription (`transcriber.py`)

- Each chunk is sent to `client.audio.transcriptions.create` with
  `response_format="text"`.
- Results are concatenated and saved to
  `data/transcripts/<video_id>.txt`.
- A `progress(done, total)` callback drives the Streamlit progress bar.

### 4. Indexing (`vectorstore.py`)

- `RecursiveCharacterTextSplitter` (1000 chars, 150 overlap) splits the
  transcript on paragraph → sentence → word boundaries.
- Each chunk is embedded with `OpenAIEmbeddings` and stored in FAISS.
- Saved locally via `FAISS.save_local()` under `data/indexes/<video_id>/` and
  reloaded with `allow_dangerous_deserialization=True` (safe because we wrote
  the file ourselves).

### 5. Retrieval QA (`qa.py`)

A minimal LCEL-style chain composed by hand from `langchain-core` primitives:

```python
docs = retriever.invoke(question)                 # top-k from FAISS
context = "\n\n".join(d.page_content for d in docs)
prompt = _PROMPT.invoke({"context": context, "question": question})
answer = ChatOpenAI(...).invoke(prompt)
```

The prompt explicitly constrains the model:

> *"Answer … using only the transcript excerpts provided below. If the answer
> is not contained in the excerpts, say you don't know."*

This keeps hallucination low and makes the "I don't know" path reliable.

---

## 💰 Cost estimate

Typical cost for a 10-minute video using the default models (April 2026 prices):

| Step | API | Approx. cost |
|---|---|---|
| Transcription | Whisper (`whisper-1`) | ~$0.06 (10 min × $0.006/min) |
| Embedding | `text-embedding-3-small` | < $0.001 (one-time) |
| Each Q&A turn | `gpt-4o-mini` | ~$0.0002 – $0.001 |

A $5 balance covers **hundreds of videos** under an hour long. Because
transcripts and indexes are cached, you only pay transcription + embedding
**once per video**.

---

## 🧱 Tech stack

- **UI** — [Streamlit](https://streamlit.io/)
- **Download** — [yt-dlp](https://github.com/yt-dlp/yt-dlp)
- **Audio chunking** — [pydub](https://github.com/jiaaro/pydub) + ffmpeg
- **Speech-to-text** — OpenAI Whisper API
- **Embeddings & chat** — OpenAI (`text-embedding-3-small`, `gpt-4o-mini`)
- **Vector store** — [FAISS](https://github.com/facebookresearch/faiss) (CPU)
- **Orchestration** — [LangChain](https://python.langchain.com/) (`langchain-core`,
  `langchain-openai`, `langchain-community`, `langchain-text-splitters`)

---

## 🛣️ Roadmap / ideas

- [ ] Timestamp-aware retrieval (`response_format="verbose_json"` → jump the
      embedded player to cited moments).
- [ ] Multi-video libraries with cross-video search.
- [ ] Streaming answers (token-by-token) in the chat UI.
- [ ] Swap OpenAI for local/free backends (Groq Whisper, local embeddings via
      `sentence-transformers`, Ollama for chat).
- [ ] Unit tests for `video_key`, the splitter, and `QAChain` with a mock
      retriever.

---

## 📄 License

This project is provided as-is for personal and educational use. Respect
YouTube's Terms of Service and the copyright of video creators when using it.
