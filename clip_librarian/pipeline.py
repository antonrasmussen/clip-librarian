from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from clip_librarian.config import Settings, load_settings
from clip_librarian.dry_run import fake_analysis
from clip_librarian.glimmer import GlimmerClient, GlimmerError
from clip_librarian.jsonutil import as_float, as_str, as_str_list
from clip_librarian.models import (
    Chapter,
    ClipAnalysis,
    ClipRecord,
    Diagram,
    GlossaryEntry,
    TimeRange,
    TranscriptSegment,
)
from clip_librarian.transcribe import full_transcript, slice_transcript, transcribe, whisper_available
from clip_librarian.video import (
    chunk_ranges,
    detect_scenes,
    extract_contact_sheet_frames,
    extract_frame,
    probe,
    scene_windows,
    transcode_chunk,
)
from clip_librarian.wiki import WikiStore, analysis_from_merged_json, slugify
from clip_librarian.youtube import (
    YoutubeError,
    download_youtube,
    is_youtube_url,
    looks_like_url,
    parse_vtt,
)

Progress = Callable[[str], None]
IngestMode = Literal["full", "scenes", "dry"]


@dataclass
class IngestOptions:
    mode: IngestMode = "full"
    whisper: bool = True
    chunk_s: float = 45.0
    overlap_s: float = 2.0
    max_chunks: int = 0
    scene_threshold: float = 0.28
    refine_diagrams: bool = True
    max_refine: int = 12
    prefer_captions: bool = True


def ingest(
    source: str | Path,
    options: IngestOptions | None = None,
    settings: Settings | None = None,
    progress: Progress | None = None,
) -> ClipRecord:
    record = None
    for event, payload in ingest_iter(source, options=options, settings=settings):
        if event == "status" and progress:
            progress(str(payload))
        elif event == "done":
            record = payload
    if record is None:
        raise RuntimeError("ingest finished without a clip record")
    return record


def ingest_iter(
    source: str | Path,
    options: IngestOptions | None = None,
    settings: Settings | None = None,
) -> Iterator[tuple[str, Any]]:
    opts = options or IngestOptions()
    cfg = settings or load_settings()
    raw = str(source).strip()
    source_url = ""
    caption_path: Path | None = None
    display_name: str

    if is_youtube_url(raw):
        yield "status", f"Downloading YouTube video…\n{raw}"
        downloaded = download_youtube(
            raw,
            cfg.downloads_dir,
            max_height=cfg.ytdlp_max_height,
            cookies=cfg.ytdlp_cookies,
        )
        src = downloaded.path
        source_url = downloaded.url
        display_name = downloaded.title or src.name
        caption_path = downloaded.caption_path if opts.prefer_captions else None
        yield "status", f"Saved {src.name} · {display_name}"
    else:
        if looks_like_url(raw):
            raise YoutubeError(
                f"Only YouTube URLs are supported as remote input (got {raw}). "
                "Upload a file or pass a youtube.com / youtu.be link."
            )
        src = Path(raw).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(src)
        display_name = src.name

    yield "status", f"Probing {src.name}…"
    info = probe(src)
    yield "status", f"Duration {info.duration_s:.1f}s · {info.width}x{info.height}"

    wiki = WikiStore(cfg.wiki_dir, cfg.index_path)
    clip_id = wiki.new_clip_id(display_name)
    media_root = cfg.media_dir / clip_id
    media_root.mkdir(parents=True, exist_ok=True)
    diagrams_dir = wiki.clip_dir(clip_id) / "diagrams"

    segments: list[TranscriptSegment] = []
    transcript_text = ""
    if caption_path and caption_path.exists():
        segments = parse_vtt(caption_path)
        transcript_text = full_transcript(segments)
        yield "status", f"YouTube captions: {len(segments)} cues ({caption_path.name})."
    elif opts.whisper:
        if not whisper_available():
            yield "status", "Whisper requested but faster-whisper is not installed — skipping."
        else:
            yield "status", f"Transcribing with Whisper ({cfg.whisper_model})…"
            segments = transcribe(src, cfg.whisper_model)
            transcript_text = full_transcript(segments)
            yield "status", f"Transcript: {len(segments)} segments."

    yield "status", f"Planning windows ({opts.mode})…"
    windows = _plan_windows(src, info.duration_s, opts)
    yield "status", f"{len(windows)} visual window(s)."

    use_glimmer = opts.mode != "dry"
    if use_glimmer:
        yield "status", f"Connecting to Muse Glimmer at {cfg.glimmer_base_url}…"
        try:
            client = GlimmerClient(
                base_url=cfg.glimmer_base_url,
                model=cfg.glimmer_model,
                api_key=cfg.glimmer_api_key,
                media_mode=cfg.glimmer_media_mode,
                prefer_video=cfg.glimmer_prefer_video,
            )
            client.health()
        except GlimmerError as exc:
            yield "status", (
                f"{exc}\n"
                "Continuing in dry-run (wiki structure + captions, no model notes).\n"
                "Start llama.cpp for real analysis:\n"
                "  llama serve -hf meta-models/Muse-Glimmer-30B-GGUF --port 8080 --ctx-size 32768"
            )
            use_glimmer = False

    if not use_glimmer:
        scenes = detect_scenes(src, opts.scene_threshold) if windows else []
        analysis = fake_analysis(
            source_name=display_name,
            duration_s=info.duration_s,
            windows=windows,
            scene_times=scenes,
            transcript=transcript_text,
            mode="dry",
            source_url=source_url,
        )
        _extract_diagram_stills(src, diagrams_dir, analysis)
        record = wiki.write(clip_id, analysis)
        yield "status", f"Wrote dry-run wiki → {record.wiki_dir}"
        yield "done", record
        return

    chunk_notes: list[dict[str, Any]] = []
    for i, window in enumerate(windows, start=1):
        kind = "video + Glimmer" if client.prefer_video else "stills + Glimmer"
        yield "status", (
            f"Chunk {i}/{len(windows)} · {window.start_s:.1f}–{window.end_s:.1f}s "
            f"({kind})…"
        )
        chunk_path = media_root / f"chunk-{i:03d}.mp4"
        frames_dir = media_root / f"chunk-{i:03d}-frames"
        frame_paths = None
        if client.prefer_video:
            transcode_chunk(src, chunk_path, window.start_s, window.duration_s, max_frames=8)
        else:
            frame_paths = extract_contact_sheet_frames(
                src,
                frames_dir,
                window.start_s,
                window.end_s,
                max_frames=3,
                duration_s=info.duration_s,
            )
        try:
            note = client.analyze_chunk(
                filename=display_name,
                chunk_index=i,
                chunk_count=len(windows),
                start_s=window.start_s,
                end_s=window.end_s,
                transcript_slice=slice_transcript(segments, window.start_s, window.end_s),
                video_path=chunk_path if client.prefer_video else src,
                frame_paths=frame_paths,
            )
        except GlimmerError:
            if frame_paths is None:
                yield "status", "Video ingest failed — falling back to still frames…"
                frame_paths = extract_contact_sheet_frames(
                    src,
                    frames_dir,
                    window.start_s,
                    window.end_s,
                    max_frames=3,
                    duration_s=info.duration_s,
                )
                note = client.analyze_chunk(
                    filename=display_name,
                    chunk_index=i,
                    chunk_count=len(windows),
                    start_s=window.start_s,
                    end_s=window.end_s,
                    transcript_slice=slice_transcript(segments, window.start_s, window.end_s),
                    video_path=chunk_path,
                    frame_paths=frame_paths,
                )
            else:
                raise
        note["_window"] = {"start_s": window.start_s, "end_s": window.end_s}
        chunk_notes.append(note)

    yield "status", "Synthesizing archive…"
    try:
        merged = client.synthesize(
            filename=display_name,
            duration_s=info.duration_s,
            chunk_notes=chunk_notes,
        )
        analysis = analysis_from_merged_json(
            merged,
            source_name=display_name,
            duration_s=info.duration_s,
            transcript=transcript_text,
            mode=opts.mode,
            source_url=source_url,
        )
    except (GlimmerError, ValueError) as exc:
        yield "status", f"Synthesis failed ({exc}); merging chunks locally."
        analysis = _fallback_merge(
            chunk_notes,
            source_name=display_name,
            duration_s=info.duration_s,
            transcript=transcript_text,
            mode=opts.mode,
            source_url=source_url,
        )

    _extract_diagram_stills(src, diagrams_dir, analysis)

    if opts.refine_diagrams and analysis.diagrams:
        yield "status", "Refining diagram stills…"
        for diagram in analysis.diagrams[: opts.max_refine]:
            if diagram.image_path is None or not diagram.image_path.exists():
                continue
            try:
                refined = client.refine_diagram(
                    diagram.image_path,
                    diagram.timestamp_s,
                    diagram.kind,
                    diagram.title,
                )
            except (GlimmerError, ValueError):
                continue
            diagram.title = as_str(refined.get("title"), diagram.title)
            kind = as_str(refined.get("kind"), diagram.kind).lower()
            if kind in {"slide", "whiteboard", "chart", "screenshot", "other"}:
                diagram.kind = kind
            diagram.description = as_str(refined.get("description"), diagram.description)
            text = as_str(refined.get("text_in_frame"))
            if text:
                diagram.text_in_frame = text

    record = wiki.write(clip_id, analysis)
    yield "status", f"Wiki ready → {record.wiki_dir}"
    yield "done", record


def _plan_windows(src: Path, duration_s: float, opts: IngestOptions) -> list[TimeRange]:
    if opts.mode == "scenes":
        scenes = detect_scenes(src, opts.scene_threshold)
        max_windows = opts.max_chunks or 24
        windows = scene_windows(scenes, duration_s, max_windows=max_windows)
        return windows or chunk_ranges(duration_s, opts.chunk_s, opts.overlap_s, max_windows)
    if opts.mode == "dry":
        scenes = detect_scenes(src, opts.scene_threshold)
        if scenes:
            return scene_windows(scenes, duration_s, max_windows=opts.max_chunks or 16)
        return chunk_ranges(duration_s, opts.chunk_s, opts.overlap_s, opts.max_chunks or 8)
    return chunk_ranges(duration_s, opts.chunk_s, opts.overlap_s, opts.max_chunks)


def _extract_diagram_stills(src: Path, dest_dir: Path, analysis: ClipAnalysis) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    for diagram in analysis.diagrams:
        stamp = max(0.0, diagram.timestamp_s)
        base = f"{int(stamp):05d}-{slugify(diagram.title, fallback='figure')}"
        name = base
        n = 2
        while name in used:
            name = f"{base}-{n}"
            n += 1
        used.add(name)
        dest = dest_dir / f"{name}.jpg"
        try:
            extract_frame(src, dest, stamp, duration_s=analysis.duration_s)
            diagram.image_path = dest
        except Exception:
            diagram.image_path = None


def _fallback_merge(
    chunk_notes: list[dict[str, Any]],
    *,
    source_name: str,
    duration_s: float,
    transcript: str,
    mode: str,
    source_url: str = "",
) -> ClipAnalysis:
    chapters: list[Chapter] = []
    diagrams: list[Diagram] = []
    glossary: list[GlossaryEntry] = []
    quotes: list[str] = []
    summaries: list[str] = []
    for note in chunk_notes:
        title = as_str(note.get("chunk_title"), "Untitled chunk")
        summary = as_str(note.get("summary"))
        window = note.get("_window") or {}
        start_s = as_float(window.get("start_s"))
        end_s = as_float(window.get("end_s"))
        raw_chapters = note.get("chapters") or []
        if isinstance(raw_chapters, list) and raw_chapters:
            for raw in raw_chapters:
                if not isinstance(raw, dict):
                    continue
                chapters.append(
                    Chapter(
                        title=as_str(raw.get("title"), title),
                        start_s=as_float(raw.get("start_s"), start_s),
                        end_s=as_float(raw.get("end_s"), end_s),
                        summary=as_str(raw.get("summary"), summary),
                        key_points=as_str_list(raw.get("key_points")),
                    )
                )
        else:
            chapters.append(
                Chapter(title=title, start_s=start_s, end_s=end_s, summary=summary, key_points=[])
            )
        if summary:
            summaries.append(summary)
        for raw in note.get("diagrams") or []:
            if not isinstance(raw, dict):
                continue
            diagrams.append(
                Diagram(
                    timestamp_s=as_float(raw.get("timestamp_s"), start_s),
                    title=as_str(raw.get("title"), "Figure"),
                    kind=as_str(raw.get("kind"), "other"),
                    description=as_str(raw.get("description")),
                    text_in_frame=as_str(raw.get("text_in_frame")),
                )
            )
        for raw in note.get("glossary") or []:
            if isinstance(raw, dict) and as_str(raw.get("term")):
                glossary.append(
                    GlossaryEntry(
                        term=as_str(raw.get("term")),
                        definition=as_str(raw.get("definition")),
                    )
                )
        quotes.extend(as_str_list(note.get("notable_quotes")))

    seen_terms: set[str] = set()
    unique_glossary: list[GlossaryEntry] = []
    for entry in glossary:
        key = entry.term.lower()
        if key in seen_terms:
            continue
        seen_terms.add(key)
        unique_glossary.append(entry)

    return ClipAnalysis(
        title=Path(source_name).stem,
        overview=" ".join(summaries[:4]).strip() or "No overview generated.",
        source_name=source_name,
        duration_s=duration_s,
        chapters=chapters,
        diagrams=diagrams,
        glossary=unique_glossary,
        notable_quotes=quotes,
        transcript=transcript,
        mode=mode,
        source_url=source_url,
    )
