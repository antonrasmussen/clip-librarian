from __future__ import annotations

import os
import re
import shutil
from functools import lru_cache
from pathlib import Path

INSTALL_HINT = (
    "Install FFmpeg and add it to PATH, e.g.\n"
    "  Windows:  winget install Gyan.FFmpeg\n"
    "  macOS:    brew install ffmpeg\n"
    "  Linux:    sudo apt install ffmpeg\n"
    "Or: pip install imageio-ffmpeg   (Clip Librarian will use the bundled binary).\n"
    "If you just installed FFmpeg, open a new terminal — this process may still "
    "have the old PATH."
)


class FfmpegError(RuntimeError):
    pass


def winget_ffmpeg_dirs(packages_root: Path) -> list[Path]:
    """Directories under a WinGet Packages root that contain ffmpeg.exe."""
    if not packages_root.is_dir():
        return []
    seen: set[Path] = set()
    out: list[Path] = []
    for exe in packages_root.glob("Gyan.FFmpeg*/**/ffmpeg.exe"):
        parent = exe.parent.resolve()
        if parent not in seen:
            seen.add(parent)
            out.append(parent)
    return out


def _windows_registry_path() -> str:
    if os.name != "nt":
        return ""
    try:
        import winreg
    except ImportError:
        return ""
    chunks: list[str] = []
    keys = (
        (winreg.HKEY_CURRENT_USER, r"Environment"),
        (
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ),
    )
    for hive, subkey in keys:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _ = winreg.QueryValueEx(key, "Path")
        except OSError:
            continue
        if value:
            chunks.append(os.path.expandvars(str(value)))
    return os.pathsep.join(chunks)


def _merge_path(*chunks: str) -> str:
    seen: set[str] = set()
    parts: list[str] = []
    for chunk in chunks:
        for item in chunk.split(os.pathsep):
            item = item.strip()
            if not item:
                continue
            marker = item.lower()
            if marker in seen:
                continue
            seen.add(marker)
            parts.append(item)
    return os.pathsep.join(parts)


def _extra_ffmpeg_dirs() -> list[Path]:
    dirs: list[Path] = []
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    dirs.extend(winget_ffmpeg_dirs(Path(local) / "Microsoft" / "WinGet" / "Packages"))
    for candidate in (
        Path(r"C:\ffmpeg\bin"),
        Path(r"C:\Program Files\ffmpeg\bin"),
        Path(r"C:\Program Files\Gyan\FFmpeg\bin"),
    ):
        if (candidate / "ffmpeg.exe").is_file() or (candidate / "ffmpeg").is_file():
            dirs.append(candidate)
    return dirs


def _prepend_to_path(directories: list[Path]) -> None:
    if not directories:
        return
    os.environ["PATH"] = _merge_path(
        os.pathsep.join(str(d) for d in directories),
        os.environ.get("PATH", ""),
    )


def _refresh_windows_path() -> None:
    if os.name != "nt":
        return
    os.environ["PATH"] = _merge_path(_windows_registry_path(), os.environ.get("PATH", ""))
    _prepend_to_path(_extra_ffmpeg_dirs())


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    if os.name == "nt":
        _refresh_windows_path()
        found = shutil.which("ffmpeg")
        if found:
            return found
        for directory in _extra_ffmpeg_dirs():
            exe = directory / "ffmpeg.exe"
            if exe.is_file():
                _prepend_to_path([directory])
                return str(exe)
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled:
            _prepend_to_path([Path(bundled).parent])
            return bundled
    except Exception:
        pass
    return None


@lru_cache(maxsize=1)
def ffprobe_exe() -> str | None:
    found = shutil.which("ffprobe")
    if found:
        return found
    ffmpeg = ffmpeg_exe()
    if ffmpeg:
        sibling = Path(ffmpeg).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sibling.is_file():
            return str(sibling)
    if os.name == "nt":
        _refresh_windows_path()
        found = shutil.which("ffprobe")
        if found:
            return found
    return None


def require_ffmpeg() -> str:
    exe = ffmpeg_exe()
    if not exe:
        raise FfmpegError("ffmpeg not found.\n" + INSTALL_HINT)
    return exe


_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_SIZE = re.compile(r"Video:.*?(\d{2,5})x(\d{2,5})")
_FPS = re.compile(r"(\d+(?:\.\d+)?)\s*fps", re.I)


def parse_ffmpeg_probe(stderr: str) -> tuple[float, int, int, float | None]:
    """Parse `ffmpeg -i` banner text into duration / width / height / fps."""
    duration = 0.0
    match = _DURATION.search(stderr or "")
    if match:
        hours, minutes, seconds = match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    width = height = 0
    size = _SIZE.search(stderr or "")
    if size:
        width, height = int(size.group(1)), int(size.group(2))
    fps: float | None = None
    fps_match = _FPS.search(stderr or "")
    if fps_match:
        try:
            fps = float(fps_match.group(1))
        except ValueError:
            fps = None
    return duration, width, height, fps
