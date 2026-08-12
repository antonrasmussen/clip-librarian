from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from clip_librarian.ffmpeg_bin import INSTALL_HINT, ffmpeg_exe
from clip_librarian.models import TranscriptSegment

_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
    "youtu.be",
    "www.youtu.be",
}

_VTT_TS = re.compile(
    r"^(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})\s+-->\s+(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"
)
_TAG = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class YoutubeDownload:
    path: Path
    title: str
    url: str
    video_id: str
    caption_path: Path | None = None


class YoutubeError(RuntimeError):
    pass


def looks_like_url(value: str) -> bool:
    text = value.strip().lower()
    return text.startswith(("http://", "https://"))


def normalize_url(value: str) -> str:
    text = value.strip()
    if text and not re.match(r"^https?://", text, re.I):
        return "https://" + text
    return text


def is_youtube_url(value: str) -> bool:
    text = value.strip()
    if not text or "\n" in text or " " in text.strip():
        return False
    parsed = urlparse(normalize_url(text))
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        return False
    if host.endswith("youtu.be"):
        return bool(parsed.path.strip("/"))
    path = parsed.path or ""
    query = parse_qs(parsed.query)
    if path.startswith("/watch"):
        return bool(query.get("v"))
    return any(path.startswith(prefix) for prefix in ("/shorts/", "/embed/", "/live/", "/v/"))


def canonical_watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def parse_vtt(path: Path) -> list[TranscriptSegment]:
    text = path.read_text(encoding="utf-8", errors="replace")
    segments: list[TranscriptSegment] = []
    lines = text.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        match = _VTT_TS.match(lines[i].strip())
        if not match:
            i += 1
            continue
        start_s = _vtt_to_seconds(match.group(1), match.group(2), match.group(3), match.group(4))
        end_s = _vtt_to_seconds(match.group(5), match.group(6), match.group(7), match.group(8))
        i += 1
        body: list[str] = []
        while i < len(lines) and lines[i].strip():
            cleaned = _TAG.sub("", lines[i]).replace("&nbsp;", " ").strip()
            if cleaned and not cleaned.startswith(("NOTE", "STYLE", "REGION")):
                body.append(cleaned)
            i += 1
        cue = " ".join(body).strip()
        if cue:
            segments.append(TranscriptSegment(start_s=start_s, end_s=end_s, text=cue))
    return segments


def youtube_format_selector(max_height: int, has_ffmpeg: bool) -> str:
    """yt-dlp format string. Avoid video+audio merge when ffmpeg is missing."""
    if has_ffmpeg:
        return (
            f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/"
            f"b[height<={max_height}][ext=mp4]/"
            f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b"
        )
    return (
        f"b[height<={max_height}][ext=mp4]/"
        f"b[ext=mp4]/"
        f"b[height<={max_height}]/"
        f"b"
    )


def download_youtube(
    url: str,
    dest_dir: Path,
    *,
    max_height: int = 720,
    cookies: str = "",
) -> YoutubeDownload:
    try:
        from yt_dlp import YoutubeDL
        from yt_dlp.utils import DownloadError
    except ImportError as exc:
        raise YoutubeError(
            "yt-dlp is not installed. pip install yt-dlp  (or pip install -e .)"
        ) from exc

    dest_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = ffmpeg_exe()
    opts: dict = {
        "paths": {"home": str(dest_dir)},
        "outtmpl": {"default": "%(id)s.%(ext)s"},
        "format": youtube_format_selector(max_height, has_ffmpeg=bool(ffmpeg)),
        "noplaylist": True,
        "restrictfilenames": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en", "en-US", "en-GB", "en.*"],
        "subtitlesformat": "vtt",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    if ffmpeg:
        opts["ffmpeg_location"] = ffmpeg
        opts["merge_output_format"] = "mp4"
    if cookies:
        cookie_path = Path(cookies).expanduser()
        if not cookie_path.exists():
            raise YoutubeError(f"YTDLP_COOKIES file not found: {cookie_path}")
        opts["cookiefile"] = str(cookie_path)

    try:
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(normalize_url(url), download=True)
    except DownloadError as exc:
        message = str(exc)
        lower = message.lower()
        if "ffmpeg" in lower and ("not installed" in lower or "merging" in lower):
            raise YoutubeError(
                "YouTube download tried to merge video+audio but ffmpeg was not found.\n"
                + INSTALL_HINT
            ) from exc
        raise YoutubeError(f"YouTube download failed: {message}") from exc

    if not info:
        raise YoutubeError(f"yt-dlp returned no metadata for {url}")
    if info.get("_type") == "playlist":
        entries = info.get("entries") or []
        if not entries:
            raise YoutubeError("Playlists are not supported; pass a single video URL.")
        info = entries[0]

    video_id = str(info.get("id") or "").strip()
    title = str(info.get("title") or video_id or "youtube-video").strip()
    watch_url = canonical_watch_url(video_id) if video_id else normalize_url(url)
    path = _resolve_download_path(dest_dir, info, video_id)
    caption = _find_caption(dest_dir, video_id)
    return YoutubeDownload(
        path=path,
        title=title,
        url=watch_url,
        video_id=video_id or path.stem,
        caption_path=caption,
    )


def _resolve_download_path(dest_dir: Path, info: dict, video_id: str) -> Path:
    requested = info.get("requested_downloads") or []
    if requested:
        filepath = requested[0].get("filepath") or requested[0].get("_filename")
        if filepath:
            candidate = Path(filepath)
            if candidate.exists():
                return candidate
    video_id = video_id or "video"
    for ext in (".mp4", ".mkv", ".webm", ".mov"):
        candidate = dest_dir / f"{video_id}{ext}"
        if candidate.exists():
            return candidate
    matches = sorted(dest_dir.glob(f"{video_id}.*"))
    media = [p for p in matches if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov", ".m4a"}]
    if media:
        return media[0]
    raise YoutubeError(f"Downloaded YouTube file not found in {dest_dir} (id={video_id})")


def _find_caption(dest_dir: Path, video_id: str) -> Path | None:
    if not video_id:
        return None
    vtss = sorted(dest_dir.glob(f"{video_id}*.vtt"))
    return vtss[0] if vtss else None


def _vtt_to_seconds(
    hours: str | None,
    minutes: str,
    seconds: str,
    millis: str,
) -> float:
    h = int(hours or 0)
    ms = int(millis.ljust(3, "0")[:3])
    return h * 3600 + int(minutes) * 60 + int(seconds) + ms / 1000.0
