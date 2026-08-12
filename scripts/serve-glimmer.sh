#!/usr/bin/env bash
# Muse Glimmer via llama.cpp. Needs a recent build with muse-glimmer + mtmd video.
# 24 GB VRAM: the official 17 GB k-quant + mmproj.
# Add --media-path "$(pwd)/data/media" if GLIMMER_MEDIA_MODE=file

set -euo pipefail
llama serve -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --ctx-size 32768 --n-gpu-layers 999
