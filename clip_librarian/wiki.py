from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from clip_librarian.models import (
    Chapter,
    ClipAnalysis,
    ClipRecord,
    Diagram,
    GlossaryEntry,
)
from clip_librarian.video import format_timestamp

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str, fallback: str = "clip") -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return slug[:60] or fallback


class WikiStore:
    def __init__(self, wiki_dir: Path, index_path: Path) -> None:
        self.wiki_dir = wiki_dir
        self.index_path = index_path
        wiki_dir.mkdir(parents=True, exist_ok=True)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_index()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.index_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_index(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS pages USING fts5(
                    clip_id,
                    title,
                    path,
                    body,
                    tokenize = 'porter'
                )
                """
            )
            conn.commit()

    def new_clip_id(self, source_name: str) -> str:
        base = slugify(Path(source_name).stem)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        clip_id = f"{base}-{stamp}"
        dest = self.wiki_dir / clip_id
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "chapters").mkdir(exist_ok=True)
        (dest / "diagrams").mkdir(exist_ok=True)
        return clip_id

    def clip_dir(self, clip_id: str) -> Path:
        return self.wiki_dir / clip_id

    def write(self, clip_id: str, analysis: ClipAnalysis) -> ClipRecord:
        root = self.clip_dir(clip_id)
        root.mkdir(parents=True, exist_ok=True)
        (root / "chapters").mkdir(exist_ok=True)
        (root / "diagrams").mkdir(exist_ok=True)

        index_md = self._render_index(analysis)
        (root / "index.md").write_text(index_md, encoding="utf-8")
        (root / "glossary.md").write_text(self._render_glossary(analysis), encoding="utf-8")
        if analysis.transcript:
            (root / "transcript.md").write_text(
                f"# Transcript\n\n{analysis.transcript}\n", encoding="utf-8"
            )

        for i, chapter in enumerate(analysis.chapters, start=1):
            name = f"{i:02d}-{slugify(chapter.title, fallback=f'chapter-{i}')}.md"
            (root / "chapters" / name).write_text(
                self._render_chapter(chapter, analysis.title), encoding="utf-8"
            )

        meta = {
            "clip_id": clip_id,
            "title": analysis.title,
            "source_name": analysis.source_name,
            "source_url": analysis.source_url,
            "duration_s": analysis.duration_s,
            "mode": analysis.mode,
            "chapter_count": len(analysis.chapters),
            "diagram_count": len(analysis.diagrams),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (root / "_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        serializable = asdict(analysis)
        for diagram in serializable.get("diagrams", []):
            path = diagram.get("image_path")
            diagram["image_path"] = str(path) if path else None
        (root / "analysis.json").write_text(
            json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        self._reindex_clip(clip_id)
        diagram_paths = [
            d.image_path for d in analysis.diagrams if d.image_path and d.image_path.exists()
        ]
        return ClipRecord(
            clip_id=clip_id,
            analysis=analysis,
            wiki_dir=root,
            index_md=root / "index.md",
            diagram_paths=diagram_paths,
        )

    def list_clips(self) -> list[dict[str, str]]:
        clips: list[dict[str, str]] = []
        if not self.wiki_dir.exists():
            return clips
        for meta_path in sorted(self.wiki_dir.glob("*/_meta.json"), reverse=True):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            clips.append(
                {
                    "clip_id": meta.get("clip_id") or meta_path.parent.name,
                    "title": meta.get("title") or meta_path.parent.name,
                    "source_name": meta.get("source_name") or "",
                    "mode": meta.get("mode") or "",
                }
            )
        return clips

    def page_paths(self, clip_id: str) -> list[Path]:
        root = self.clip_dir(clip_id)
        if not root.exists():
            return []
        pages = [root / "index.md"]
        if (root / "glossary.md").exists():
            pages.append(root / "glossary.md")
        if (root / "transcript.md").exists():
            pages.append(root / "transcript.md")
        pages.extend(sorted((root / "chapters").glob("*.md")))
        return [p for p in pages if p.exists()]

    def read_page(self, clip_id: str, relpath: str) -> str:
        path = (self.clip_dir(clip_id) / relpath).resolve()
        root = self.clip_dir(clip_id).resolve()
        if root not in path.parents and path != root:
            raise ValueError("invalid page path")
        if not path.exists() or path.suffix != ".md":
            raise FileNotFoundError(relpath)
        return path.read_text(encoding="utf-8")

    def search(self, query: str, limit: int = 20) -> list[dict[str, str]]:
        q = query.strip()
        if not q:
            return []
        variants = [q, f'"{q}"', " AND ".join(q.split())]
        rows = []
        with self._connect() as conn:
            for variant in variants:
                try:
                    rows = conn.execute(
                        """
                        SELECT clip_id, title, path,
                               snippet(pages, 3, '**', '**', '…', 24) AS snip
                        FROM pages
                        WHERE pages MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (variant, limit),
                    ).fetchall()
                    if rows:
                        break
                except sqlite3.OperationalError:
                    continue
        return [
            {
                "clip_id": row["clip_id"],
                "title": row["title"],
                "path": row["path"],
                "snippet": row["snip"],
            }
            for row in rows
        ]

    def _reindex_clip(self, clip_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM pages WHERE clip_id = ?", (clip_id,))
            for page in self.page_paths(clip_id):
                rel = page.relative_to(self.clip_dir(clip_id)).as_posix()
                body = page.read_text(encoding="utf-8")
                heading = next(
                    (line[2:].strip() for line in body.splitlines() if line.startswith("# ")),
                    page.stem,
                )
                conn.execute(
                    "INSERT INTO pages (clip_id, title, path, body) VALUES (?, ?, ?, ?)",
                    (clip_id, heading, rel, body),
                )
            conn.commit()

    def _render_index(self, analysis: ClipAnalysis) -> str:
        if analysis.source_url:
            source_line = (
                f"Source: [{analysis.source_name}]({analysis.source_url}) · "
                f"Duration: {format_timestamp(analysis.duration_s)} · Mode: `{analysis.mode}`"
            )
        else:
            source_line = (
                f"Source: `{analysis.source_name}` · "
                f"Duration: {format_timestamp(analysis.duration_s)} · Mode: `{analysis.mode}`"
            )
        lines = [
            f"# {analysis.title}",
            "",
            source_line,
            "",
            "## Overview",
            "",
            analysis.overview.strip() or "_No overview._",
            "",
            "## Chapters",
            "",
        ]
        if not analysis.chapters:
            lines.append("_No chapters._")
        for i, chapter in enumerate(analysis.chapters, start=1):
            name = f"{i:02d}-{slugify(chapter.title, fallback=f'chapter-{i}')}.md"
            lines.append(
                f"- [{format_timestamp(chapter.start_s)}–{format_timestamp(chapter.end_s)}] "
                f"[[chapters/{name}|{chapter.title}]] — {chapter.summary.splitlines()[0] if chapter.summary else ''}"
            )
        lines += ["", "## Diagrams", ""]
        if not analysis.diagrams:
            lines.append("_No diagrams captured._")
        for diagram in analysis.diagrams:
            rel = ""
            if diagram.image_path is not None:
                rel = f"diagrams/{diagram.image_path.name}"
            stamp = format_timestamp(diagram.timestamp_s)
            if rel:
                lines.append(f"### {stamp} · {diagram.title}")
                lines.append("")
                lines.append(f"![[{rel}]]")
                lines.append("")
                lines.append(diagram.description)
                if diagram.text_in_frame:
                    lines += ["", "```", diagram.text_in_frame.strip(), "```"]
                lines.append("")
            else:
                lines.append(f"- **{stamp} · {diagram.title}** ({diagram.kind}): {diagram.description}")
        if analysis.notable_quotes:
            lines += ["", "## Notable lines", ""]
            for quote in analysis.notable_quotes:
                lines.append(f"> {quote}")
        lines += ["", "## See also", "", "- [[glossary.md|Glossary]]"]
        if analysis.transcript:
            lines.append("- [[transcript.md|Transcript]]")
        lines.append("")
        return "\n".join(lines)

    def _render_glossary(self, analysis: ClipAnalysis) -> str:
        lines = [f"# Glossary — {analysis.title}", ""]
        if not analysis.glossary:
            lines.append("_No terms extracted._\n")
            return "\n".join(lines)
        for entry in sorted(analysis.glossary, key=lambda e: e.term.lower()):
            lines += [f"## {entry.term}", "", entry.definition.strip(), ""]
        return "\n".join(lines)

    def _render_chapter(self, chapter: Chapter, clip_title: str) -> str:
        lines = [
            f"# {chapter.title}",
            "",
            f"_{clip_title} · {format_timestamp(chapter.start_s)}–{format_timestamp(chapter.end_s)}_",
            "",
            chapter.summary.strip(),
            "",
        ]
        if chapter.key_points:
            lines.append("## Key points")
            lines.append("")
            for point in chapter.key_points:
                lines.append(f"- {point}")
            lines.append("")
        return "\n".join(lines)


def analysis_from_merged_json(
    payload: dict,
    *,
    source_name: str,
    duration_s: float,
    transcript: str,
    mode: str,
    source_url: str = "",
) -> ClipAnalysis:
    from clip_librarian.jsonutil import as_float, as_str, as_str_list

    chapters: list[Chapter] = []
    for raw in payload.get("chapters") or []:
        if not isinstance(raw, dict):
            continue
        chapters.append(
            Chapter(
                title=as_str(raw.get("title"), "Untitled"),
                start_s=as_float(raw.get("start_s")),
                end_s=as_float(raw.get("end_s")),
                summary=as_str(raw.get("summary")),
                key_points=as_str_list(raw.get("key_points")),
            )
        )
    diagrams: list[Diagram] = []
    for raw in payload.get("diagrams") or []:
        if not isinstance(raw, dict):
            continue
        kind = as_str(raw.get("kind"), "other").lower()
        if kind not in {"slide", "whiteboard", "chart", "screenshot", "other"}:
            kind = "other"
        diagrams.append(
            Diagram(
                timestamp_s=as_float(raw.get("timestamp_s")),
                title=as_str(raw.get("title"), "Untitled figure"),
                kind=kind,
                description=as_str(raw.get("description")),
                text_in_frame=as_str(raw.get("text_in_frame") or raw.get("transcription")),
            )
        )
    glossary: list[GlossaryEntry] = []
    for raw in payload.get("glossary") or []:
        if isinstance(raw, dict):
            term = as_str(raw.get("term"))
            definition = as_str(raw.get("definition"))
            if term:
                glossary.append(GlossaryEntry(term=term, definition=definition))
    return ClipAnalysis(
        title=as_str(payload.get("title"), Path(source_name).stem),
        overview=as_str(payload.get("overview")),
        source_name=source_name,
        duration_s=duration_s,
        chapters=chapters,
        diagrams=diagrams,
        glossary=glossary,
        notable_quotes=as_str_list(payload.get("notable_quotes")),
        transcript=transcript,
        mode=mode,
        source_url=source_url,
    )
