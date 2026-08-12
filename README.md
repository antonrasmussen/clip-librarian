# Clip Librarian

Local recordings → a searchable markdown wiki.

[Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) watches the video (slides, whiteboards, UI, diagrams). Optional [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes audio on the same machine. Pages land in Obsidian-friendly markdown with FTS5 search. Nothing is uploaded.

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
- [FFmpeg](https://ffmpeg.org/) on `PATH` (`ffmpeg` + `ffprobe`)
- A Muse Glimmer server for real analysis (skip with `--mode dry`)
  - **24 GB VRAM:** `llama serve -hf meta-models/Muse-Glimmer-30B-GGUF`
  - Official files: `muse-glimmer-30B-kquant-17gb.gguf` + `mmproj-kquant.gguf`
  - Needs a **recent** llama.cpp (architecture `muse-glimmer` + `input_video`)

## Setup

```bash
cd clip-librarian
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[whisper]"
cp .env.example .env   # optional
```

Start Glimmer (another terminal):

```bash
# Windows
scripts\serve-glimmer.cmd

# macOS / Linux
bash scripts/serve-glimmer.sh
```

Or by hand:

```bash
llama serve -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --ctx-size 32768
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
# try the wiki without a GPU
python -m clip_librarian ingest talk.mp4 --mode dry

# faster pass over a long lecture
python -m clip_librarian ingest talk.mp4 --mode scenes --max-chunks 20

# full dense pass
python -m clip_librarian ingest talk.mp4 --mode full --chunk-seconds 45

python -m clip_librarian list
python -m clip_librarian search "residual stream"
```

## How a pass works

1. Probe duration with ffprobe.
2. Optional Whisper over the original file (keeps audio; visual chunks are silent).
3. Plan windows (`full` or `scenes`).
4. Transcode each window to **2 fps, max 480p** H.264 — matches Glimmer’s sampler and stays under 96 frames.
5. Send `input_video` to the OpenAI-compatible server. If that fails, fall back to timestamped stills.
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
| `CLIP_LIBRARIAN_DATA` | `./data` | Wiki, media chunks, SQLite |
| `WHISPER_MODEL` | `base.en` | faster-whisper size |

Works with any OpenAI-compatible Glimmer host, including [Inference Endpoints](https://huggingface.co/meta-models/Muse-Glimmer-30B). Keep `GLIMMER_BASE_URL` pointed at `/v1`.

## Project layout

```
clip_librarian/
  pipeline.py     ingest loop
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
