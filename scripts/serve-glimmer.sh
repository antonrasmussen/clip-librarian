#!/usr/bin/env bash
# Muse Glimmer via llama.cpp.
# Windows CUDA build: $HOME/llama.cpp  |  macOS/Linux: llama on PATH
# RTX 8 GB: KV cache on CPU (--no-kv-offload) so multimodal prompts fit; --fit on offloads layers.
# First run downloads ~19 GB (17 GB k-quant + mmproj) from Hugging Face.
# llama.cpp mtmd needs ffprobe next to llama.exe (or on PATH) to decode video.

set -euo pipefail

find_ffprobe() {
  if command -v ffprobe.exe >/dev/null 2>&1; then
    command -v ffprobe.exe
    return 0
  fi
  if command -v ffprobe >/dev/null 2>&1; then
    command -v ffprobe
    return 0
  fi
  local root="${LOCALAPPDATA:-$HOME/AppData/Local}/Microsoft/WinGet/Packages"
  local probe=""
  if [[ -d "$root" ]]; then
    probe="$(ls -1d "$root"/Gyan.FFmpeg*/ffmpeg-*/bin/ffprobe.exe 2>/dev/null | head -n 1 || true)"
    if [[ -z "$probe" ]]; then
      probe="$(find "$root" -name ffprobe.exe 2>/dev/null | head -n 1 || true)"
    fi
  fi
  [[ -n "$probe" ]] && printf '%s\n' "$probe"
}

link_ffmpeg_beside_llama() {
  local llama_home="${1:-}"
  local probe="${2:-}"
  [[ -n "$llama_home" && -d "$llama_home" && -n "$probe" && -f "$probe" ]] || return 0
  local bin_dir
  bin_dir="$(dirname "$probe")"
  local name src dest
  for name in ffmpeg.exe ffprobe.exe ffmpeg ffprobe; do
    src="$bin_dir/$name"
    dest="$llama_home/$name"
    [[ -f "$src" && ! -e "$dest" ]] || continue
    if command -v cygpath >/dev/null 2>&1; then
      # //c and //H: MSYS converts single-/ switches into paths; cmd.exe still sees /c and /H.
      cmd.exe //c mklink //H "$(cygpath -w "$dest")" "$(cygpath -w "$src")" >/dev/null 2>&1 \
        || cp "$src" "$dest"
    else
      ln -f "$src" "$dest" 2>/dev/null || cp "$src" "$dest"
    fi
  done
}

PROBE="$(find_ffprobe || true)"
LLAMA_HOME="${LLAMA_HOME:-$HOME/llama.cpp}"
if [[ -n "$PROBE" ]]; then
  export PATH="$(dirname "$PROBE"):$PATH"
  echo "Using FFmpeg at $(dirname "$PROBE")"
  link_ffmpeg_beside_llama "$LLAMA_HOME" "$PROBE"
else
  echo "warning: ffprobe not found; llama.cpp cannot decode video (still-frame fallback only)" >&2
fi

ARGS=(-hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --ctx-size 16384 --no-kv-offload --fit on)

if [[ -x "$LLAMA_HOME/llama.exe" ]]; then
  cd "$LLAMA_HOME"
  exec "$LLAMA_HOME/llama.exe" serve "${ARGS[@]}"
fi
if [[ -x "$LLAMA_HOME/llama" ]]; then
  cd "$LLAMA_HOME"
  exec "$LLAMA_HOME/llama" serve "${ARGS[@]}"
fi
if command -v llama >/dev/null 2>&1; then
  exec llama serve "${ARGS[@]}"
fi
if command -v llama-server >/dev/null 2>&1; then
  exec llama-server "${ARGS[@]}"
fi

echo "llama.cpp not found. Install a recent build (muse-glimmer + mtmd) and retry." >&2
echo "Windows CUDA zip: https://github.com/ggml-org/llama.cpp/releases" >&2
exit 1
