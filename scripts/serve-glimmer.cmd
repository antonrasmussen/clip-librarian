@echo off
REM Muse Glimmer via llama.cpp (CUDA build expected at %%USERPROFILE%%\llama.cpp).
REM RTX 8 GB: --fit on keeps layers + context inside VRAM; the rest stays on CPU.
REM First run downloads ~19 GB (17 GB k-quant + mmproj) from Hugging Face.

set "LLAMA_HOME=%USERPROFILE%\llama.cpp"
if not exist "%LLAMA_HOME%\llama.exe" if not exist "%LLAMA_HOME%\llama-server.exe" (
  echo llama.cpp not found at %LLAMA_HOME%
  echo Install a Windows CUDA build from https://github.com/ggml-org/llama.cpp/releases
  exit /b 1
)

cd /d "%LLAMA_HOME%"
if exist "%LLAMA_HOME%\llama.exe" (
  "%LLAMA_HOME%\llama.exe" serve -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --fit on --fit-ctx 4096
) else (
  "%LLAMA_HOME%\llama-server.exe" -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --fit on --fit-ctx 4096
)
