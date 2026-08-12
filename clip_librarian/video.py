from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from clip_librarian.ffmpeg_bin import FfmpegError, ffprobe_exe, parse_ffmpeg_probe, require_ffmpeg
from clip_librarian.models import TimeRange

_SCENE_PTS = re.compile(r"pts_time:([\d.]+)")


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    duration_s: float
    width: int
    height: int
    fps: float | None


def probe(path: Path) -> VideoInfo:
    probe_bin = ffprobe_exe()
    if probe_bin:
        return _probe_ffprobe(path, probe_bin)
    ffmpeg = require_ffmpeg()
    return _probe_ffmpeg(path, ffmpeg)


def _probe_ffprobe(path: Path, probe_bin: str) -> VideoInfo:
    cmd = [
        probe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise FfmpegError(result.stderr.strip() or "ffprobe failed")
    payload = json.loads(result.stdout)
    duration = float(payload.get("format", {}).get("duration") or 0.0)
    width = height = 0
    fps: float | None = None
    for stream in payload.get("streams", []):
        if stream.get("codec_type") != "video":
            continue
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1"
        try:
            num, den = rate.split("/", 1)
            fps = float(num) / float(den) if float(den) else None
        except (ValueError, ZeroDivisionError):
            fps = None
        break
    if duration <= 0:
        raise FfmpegError(f"could not read duration from {path}")
    return VideoInfo(path=path, duration_s=duration, width=width, height=height, fps=fps)


def _probe_ffmpeg(path: Path, ffmpeg: str) -> VideoInfo:
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    duration, width, height, fps = parse_ffmpeg_probe((result.stderr or "") + (result.stdout or ""))
    if duration <= 0:
        raise FfmpegError(f"could not read duration from {path}")
    return VideoInfo(path=path, duration_s=duration, width=width, height=height, fps=fps)


def chunk_ranges(
    duration_s: float,
    chunk_s: float = 45.0,
    overlap_s: float = 2.0,
    max_chunks: int = 0,
) -> list[TimeRange]:
    if duration_s <= 0:
        return []
    chunk_s = max(8.0, float(chunk_s))
    overlap_s = min(max(0.0, float(overlap_s)), chunk_s / 2)
    step = max(1.0, chunk_s - overlap_s)
    ranges: list[TimeRange] = []
    start = 0.0
    while start < duration_s - 0.25:
        end = min(duration_s, start + chunk_s)
        ranges.append(TimeRange(start_s=round(start, 3), end_s=round(end, 3)))
        if end >= duration_s:
            break
        start += step
        if max_chunks and len(ranges) >= max_chunks:
            break
    return ranges


def scene_windows(
    scene_times: list[float],
    duration_s: float,
    pad_before_s: float = 4.0,
    pad_after_s: float = 12.0,
    max_windows: int = 24,
) -> list[TimeRange]:
    if duration_s <= 0:
        return []
    stamps = [0.0] + [t for t in scene_times if 0.0 < t < duration_s]
    stamps.append(duration_s)
    # de-dupe nearby cuts
    filtered: list[float] = []
    for stamp in stamps:
        if not filtered or stamp - filtered[-1] >= 3.0:
            filtered.append(stamp)
    windows: list[TimeRange] = []
    for stamp in filtered:
        start = max(0.0, stamp - pad_before_s)
        end = min(duration_s, stamp + pad_after_s)
        if windows and start <= windows[-1].end_s + 1.0:
            windows[-1] = TimeRange(windows[-1].start_s, max(windows[-1].end_s, end))
        else:
            windows.append(TimeRange(round(start, 3), round(end, 3)))
    if max_windows and len(windows) > max_windows:
        if max_windows == 1:
            return [TimeRange(0.0, min(duration_s, pad_before_s + pad_after_s))]
        # keep first, last, and evenly spaced middles
        keep = {0, len(windows) - 1}
        inner = max_windows - 2
        for i in range(inner):
            idx = 1 + round(i * (len(windows) - 3) / max(inner - 1, 1)) if inner else 1
            keep.add(min(len(windows) - 2, max(1, idx)))
        windows = [w for i, w in enumerate(windows) if i in keep]
    return windows[:max_windows] if max_windows else windows


def detect_scenes(path: Path, threshold: float = 0.28) -> list[float]:
    cmd = [
        require_ffmpeg(),
        "-hide_banner",
        "-i",
        str(path),
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-an",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    # scene timestamps land on stderr via showinfo
    blob = (result.stderr or "") + (result.stdout or "")
    times = [float(m.group(1)) for m in _SCENE_PTS.finditer(blob)]
    unique: list[float] = []
    for stamp in times:
        if not unique or abs(stamp - unique[-1]) > 0.4:
            unique.append(stamp)
    return unique


def transcode_chunk(src: Path, dest: Path, start_s: float, duration_s: float) -> Path:
    """2 fps / max-480p H.264 chunk sized for Glimmer's 96-frame cap."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        require_ffmpeg(),
        "-y",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{max(0.5, duration_s):.3f}",
        "-i",
        str(src),
        "-vf",
        "scale=-2:min(480\\,ih),fps=2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "28",
        "-an",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        raise FfmpegError(result.stderr.strip() or f"failed to write {dest}")
    return dest


def extract_frame(src: Path, dest: Path, timestamp_s: float) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        require_ffmpeg(),
        "-y",
        "-ss",
        f"{max(0.0, timestamp_s):.3f}",
        "-i",
        str(src),
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(dest),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not dest.exists():
        raise FfmpegError(result.stderr.strip() or f"failed to extract frame at {timestamp_s}s")
    return dest


def extract_contact_sheet_frames(
    src: Path,
    dest_dir: Path,
    start_s: float,
    end_s: float,
    fps: float = 2.0,
    max_frames: int = 96,
) -> list[tuple[float, Path]]:
    """Keyframe fallback when the server cannot ingest video."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    duration = max(0.5, end_s - start_s)
    interval = 1.0 / max(fps, 0.1)
    count = min(max_frames, max(1, int(duration / interval) + 1))
    frames: list[tuple[float, Path]] = []
    for i in range(count):
        ts = min(end_s, start_s + i * (duration / max(count - 1, 1)))
        out = dest_dir / f"frame-{i:03d}.jpg"
        extract_frame(src, out, ts)
        frames.append((round(ts, 3), out))
    return frames


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:d}:{secs:02d}"
