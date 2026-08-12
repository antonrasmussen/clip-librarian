#!/usr/bin/env bash
# Muse Glimmer via llama.cpp.
# Windows CUDA build: $HOME/llama.cpp  |  macOS/Linux: llama on PATH
# RTX 8 GB: --fit on keeps layers + context inside VRAM; the rest stays on CPU.
# First run downloads ~19 GB (17 GB k-quant + mmproj) from Hugging Face.

set -euo pipefail

LLAMA_HOME="${LLAMA_HOME:-$HOME/llama.cpp}"

if [[ -x "$LLAMA_HOME/llama.exe" ]]; then
  cd "$LLAMA_HOME"
  exec "$LLAMA_HOME/llama.exe" serve -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --fit on --fit-ctx 4096
fi
if [[ -x "$LLAMA_HOME/llama" ]]; then
  cd "$LLAMA_HOME"
  exec "$LLAMA_HOME/llama" serve -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --fit on --fit-ctx 4096
fi
if command -v llama >/dev/null 2>&1; then
  exec llama serve -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --fit on --fit-ctx 4096
fi
if command -v llama-server >/dev/null 2>&1; then
  exec llama-server -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --fit on --fit-ctx 4096
fi

echo "llama.cpp not found. Install a recent build (muse-glimmer + mtmd) and retry." >&2
echo "Windows CUDA zip: https://github.com/ggml-org/llama.cpp/releases" >&2
exit 1
