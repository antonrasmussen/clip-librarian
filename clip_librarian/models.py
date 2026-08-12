from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TranscriptSegment:
    start_s: float
    end_s: float
    text: str


@dataclass
class TimeRange:
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass
class Chapter:
    title: str
    start_s: float
    end_s: float
    summary: str
    key_points: list[str] = field(default_factory=list)


@dataclass
class Diagram:
    timestamp_s: float
    title: str
    kind: str
    description: str
    text_in_frame: str = ""
    image_path: Path | None = None


@dataclass
class GlossaryEntry:
    term: str
    definition: str


@dataclass
class ClipAnalysis:
    title: str
    overview: str
    source_name: str
    duration_s: float
    chapters: list[Chapter] = field(default_factory=list)
    diagrams: list[Diagram] = field(default_factory=list)
    glossary: list[GlossaryEntry] = field(default_factory=list)
    notable_quotes: list[str] = field(default_factory=list)
    transcript: str = ""
    mode: str = "full"
    source_url: str = ""


@dataclass
class ClipRecord:
    clip_id: str
    analysis: ClipAnalysis
    wiki_dir: Path
    index_md: Path
    diagram_paths: list[Path] = field(default_factory=list)
