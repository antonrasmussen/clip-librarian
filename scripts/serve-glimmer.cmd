@echo off
REM Muse Glimmer via llama.cpp (CUDA build expected at %USERPROFILE%\llama.cpp).
REM RTX 8 GB: KV cache on CPU (--no-kv-offload) so multimodal prompts fit; --fit on offloads layers.
REM llama.cpp mtmd needs ffprobe next to llama.exe (or on PATH) to decode video.

set "LLAMA_HOME=%USERPROFILE%\llama.cpp"
if not exist "%LLAMA_HOME%\llama.exe" if not exist "%LLAMA_HOME%\llama-server.exe" (
  echo llama.cpp not found at %LLAMA_HOME%
  echo Install a Windows CUDA build from https://github.com/ggml-org/llama.cpp/releases
  exit /b 1
)

where ffprobe >nul 2>&1
if errorlevel 1 (
  for /f "delims=" %%I in ('dir /s /b "%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\ffprobe.exe" 2^>nul') do (
    set "PATH=%%~dpI;%PATH%"
    echo Using FFmpeg at %%~dpI
    if not exist "%LLAMA_HOME%\ffprobe.exe" mklink /H "%LLAMA_HOME%\ffprobe.exe" "%%I" >nul 2>&1
    if not exist "%LLAMA_HOME%\ffmpeg.exe" mklink /H "%LLAMA_HOME%\ffmpeg.exe" "%%~dpIffmpeg.exe" >nul 2>&1
    if not exist "%LLAMA_HOME%\ffprobe.exe" copy /Y "%%I" "%LLAMA_HOME%\ffprobe.exe" >nul
    if not exist "%LLAMA_HOME%\ffmpeg.exe" copy /Y "%%~dpIffmpeg.exe" "%LLAMA_HOME%\ffmpeg.exe" >nul
    goto :found_ffmpeg
  )
  echo warning: ffprobe not on PATH; llama.cpp cannot decode video
) else (
  for /f "delims=" %%I in ('where ffprobe') do (
    if not exist "%LLAMA_HOME%\ffprobe.exe" mklink /H "%LLAMA_HOME%\ffprobe.exe" "%%I" >nul 2>&1
    if not exist "%LLAMA_HOME%\ffmpeg.exe" mklink /H "%LLAMA_HOME%\ffmpeg.exe" "%%~dpIffmpeg.exe" >nul 2>&1
    goto :found_ffmpeg
  )
)
:found_ffmpeg

cd /d "%LLAMA_HOME%"
if exist "%LLAMA_HOME%\llama.exe" (
  "%LLAMA_HOME%\llama.exe" serve -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --ctx-size 16384 --no-kv-offload --fit on
) else (
  "%LLAMA_HOME%\llama-server.exe" -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --ctx-size 16384 --no-kv-offload --fit on
)
