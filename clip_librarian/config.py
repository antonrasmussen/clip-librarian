from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Video-first ingest unless the user explicitly disables it.
os.environ.setdefault("GLIMMER_PREFER_VIDEO", "1")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    glimmer_base_url: str
    glimmer_model: str
    glimmer_api_key: str
    glimmer_media_mode: str
    glimmer_prefer_video: bool
    data_dir: Path
    whisper_model: str
    ytdlp_max_height: int
    ytdlp_cookies: str

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def wiki_dir(self) -> Path:
        return self.data_dir / "wiki"

    @property
    def downloads_dir(self) -> Path:
        return self.data_dir / "downloads"

    @property
    def index_path(self) -> Path:
        return self.data_dir / "index.sqlite"

    def ensure_dirs(self) -> None:
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.wiki_dir.mkdir(parents=True, exist_ok=True)
        self.downloads_dir.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    data = Path(_env("CLIP_LIBRARIAN_DATA", "./data")).expanduser().resolve()
    mode = _env("GLIMMER_MEDIA_MODE", "base64").lower()
    if mode not in {"base64", "file"}:
        raise ValueError("GLIMMER_MEDIA_MODE must be 'base64' or 'file'")
    settings = Settings(
        glimmer_base_url=_env("GLIMMER_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/"),
        glimmer_model=_env("GLIMMER_MODEL", "meta-models/Muse-Glimmer-30B"),
        glimmer_api_key=_env("GLIMMER_API_KEY", "sk-no-key-required"),
        glimmer_media_mode=mode,
        glimmer_prefer_video=_env_bool("GLIMMER_PREFER_VIDEO", True),
        data_dir=data,
        whisper_model=_env("WHISPER_MODEL", "base.en"),
        ytdlp_max_height=int(_env("YTDLP_MAX_HEIGHT", "720")),
        ytdlp_cookies=_env("YTDLP_COOKIES", ""),
    )
    settings.ensure_dirs()
    return settings
