# Clip Librarian

YouTube links or local recordings → a searchable markdown wiki.

[Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) watches the video (slides, whiteboards, UI, diagrams). YouTube captions are used when present; otherwise optional [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes locally. Pages land in Obsidian-friendly markdown with FTS5 search. Glimmer analysis never leaves the machine — only the YouTube fetch talks to the internet.

Glimmer’s perception encoder samples **2 fps, max 96 frames** (~48s of dense coverage). Clip Librarian therefore **chunks** long lectures instead of sending the whole file at once.

## What you get

For each ingest:

- `data/wiki/<clip-id>/index.md` — overview, chapter index, diagram stills
- `chapters/` — timestamped notes
- `diagrams/` — extracted frames Glimmer flagged as slides / boards / charts
- `glossary.md` + `transcript.md`
- SQLite FTS across every clip

Modes:

| Mode | Behavior |
|---|---|
| `full` | Every ~45s window (best coverage, slowest) |
| `scenes` | FFmpeg scene cuts → fewer windows (good default for hour-long talks) |
| `dry` | No Glimmer. Probe + optional Whisper + keyframes so you can try the wiki UI first |

## Requirements

- Python 3.10+
- FFmpeg: system install on `PATH` **or** `pip install imageio-ffmpeg` (bundled binary; used automatically)
- A Muse Glimmer server for real analysis (skip with `--mode dry`, or ingest falls back to dry if nothing is listening on `:8080`)
  - **24 GB VRAM:** full GPU offload of the 17 GB k-quant + mmproj
  - **8 GB VRAM (e.g. RTX 3050):** hybrid CPU/GPU via `--fit on` — works, slower
  - Needs a **recent** llama.cpp (`muse-glimmer` + `input_video` / mtmd)

## Setup

```bash
cd clip-librarian
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[whisper]"
cp .env.example .env   # optional
```

FFmpeg: either `winget install Gyan.FFmpeg` (then restart the terminal) or rely on `imageio-ffmpeg`, which ships with the install above.

Start Glimmer (another terminal). First run downloads ~19 GB of weights:

```bash
# Windows (git bash or cmd) — uses %USERPROFILE%\llama.cpp if present
bash scripts/serve-glimmer.sh
# or: scripts\serve-glimmer.cmd

# macOS / Linux
bash scripts/serve-glimmer.sh
```

Or by hand:

```bash
# if llama.cpp is on PATH
llama serve -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --ctx-size 16384 --no-kv-offload --fit on

# Windows CUDA build extracted to ~/llama.cpp
~/llama.cpp/llama.exe serve -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --ctx-size 16384 --no-kv-offload --fit on
```

If you set `GLIMMER_MEDIA_MODE=file` in `.env`, also pass `--media-path /abs/path/to/clip-librarian/data/media` so llama.cpp will read local chunk files. Default is `base64` (no extra flag; chunks are re-encoded to 2 fps / 480p so they stay small).

## Run

UI:

```bash
python -m clip_librarian serve
```

Then open http://127.0.0.1:7860

CLI:

```bash
# YouTube (downloads via yt-dlp, then same pipeline)
python -m clip_librarian ingest "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --mode dry

# local file, no GPU
python -m clip_librarian ingest talk.mp4 --mode dry

# faster pass over a long lecture
python -m clip_librarian ingest talk.mp4 --mode scenes --max-chunks 20

# full dense pass
python -m clip_librarian ingest talk.mp4 --mode full --chunk-seconds 45

python -m clip_librarian list
python -m clip_librarian search "residual stream"
```

Age-restricted or bot-gated YouTube videos: export a cookies.txt from your browser and set `YTDLP_COOKIES` (see `.env.example`).

## How a pass works

1. If the input is a YouTube URL, download it with yt-dlp (≤720p) into `data/downloads/`. With FFmpeg, video+audio are merged; without it, a single progressive file is used.
2. Probe duration with ffprobe, or `ffmpeg -i` if ffprobe is missing.
3. Use YouTube captions when available; otherwise optional Whisper over the file.
4. Plan windows (`full` or `scenes`).
5. Transcode each window to a capped-fps (≤8 frames, 384p) H.264 chunk and send `input_video`. If that fails, fall back to timestamped stills (`GLIMMER_PREFER_VIDEO=0` skips straight to stills).
6. Merge chunk JSON into one archive (second Glimmer call; local merge if synthesis fails).
7. Extract diagram stills; optional still-image refine pass for OCR-ish slide text.
8. Write markdown + FTS index under `data/wiki/`.

A 45‑minute lecture in `full` mode is ~60 Glimmer calls. Use `scenes` first.

## Config

| Env | Default | Meaning |
|---|---|---|
| `GLIMMER_BASE_URL` | `http://127.0.0.1:8080/v1` | llama.cpp / vLLM / HF Endpoint |
| `GLIMMER_MODEL` | `meta-models/Muse-Glimmer-30B` | Model id the server expects |
| `GLIMMER_API_KEY` | `sk-no-key-required` | Bearer token |
| `GLIMMER_MEDIA_MODE` | `base64` | `base64` or `file` |
| `GLIMMER_PREFER_VIDEO` | `1` | try `input_video` before stills (`0` = stills only) |
| `CLIP_LIBRARIAN_DATA` | `./data` | Wiki, media chunks, SQLite |
| `WHISPER_MODEL` | `base.en` | faster-whisper size |
| `YTDLP_MAX_HEIGHT` | `720` | YouTube download cap |
| `YTDLP_COOKIES` | _(empty)_ | Netscape cookies.txt for gated videos |

Works with any OpenAI-compatible Glimmer host, including [Inference Endpoints](https://huggingface.co/meta-models/Muse-Glimmer-30B). Keep `GLIMMER_BASE_URL` pointed at `/v1`.

## Project layout

```
clip_librarian/
  pipeline.py     ingest loop
  youtube.py      yt-dlp download + VTT captions
  glimmer.py      chat/completions + video/image parts
  video.py        ffmpeg chunk / scene / frame helpers
  transcribe.py   faster-whisper
  wiki.py         markdown + FTS5
  app.py          Gradio UI
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

No GPU required for tests.
