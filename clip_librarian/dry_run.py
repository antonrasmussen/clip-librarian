from __future__ import annotations

from pathlib import Path

from clip_librarian.models import Chapter, ClipAnalysis, Diagram, GlossaryEntry, TimeRange
from clip_librarian.video import format_timestamp


def fake_analysis(
    *,
    source_name: str,
    duration_s: float,
    windows: list[TimeRange],
    scene_times: list[float],
    transcript: str,
    mode: str,
    source_url: str = "",
) -> ClipAnalysis:
    chapters: list[Chapter] = []
    for i, window in enumerate(windows, start=1):
        chapters.append(
            Chapter(
                title=f"Scene {i}",
                start_s=window.start_s,
                end_s=window.end_s,
                summary=(
                    f"Visual window {format_timestamp(window.start_s)}–"
                    f"{format_timestamp(window.end_s)} (dry-run; no Muse Glimmer)."
                ),
                key_points=["Dry-run placeholder — start llama-server to fill this in."],
            )
        )
    diagrams: list[Diagram] = []
    stamps = scene_times[:12] or [w.start_s + w.duration_s / 2 for w in windows[:8]]
    for i, ts in enumerate(stamps, start=1):
        diagrams.append(
            Diagram(
                timestamp_s=ts,
                title=f"Keyframe {i}",
                kind="screenshot",
                description="Scene-change still extracted without model analysis.",
                text_in_frame="",
            )
        )
    return ClipAnalysis(
        title=f"{Path(source_name).stem} (dry-run)",
        overview=(
            "Dry-run archive: FFmpeg probed the file, optional Whisper ran locally, "
            "and scene/chunk windows were written to the wiki. Connect Muse Glimmer "
            "and ingest again for real chaptering and diagram transcription."
        ),
        source_name=source_name,
        duration_s=duration_s,
        chapters=chapters,
        diagrams=diagrams,
        glossary=[
            GlossaryEntry(
                term="Dry-run",
                definition="Pipeline without Muse Glimmer — structure only.",
            )
        ],
        notable_quotes=[],
        transcript=transcript,
        mode=mode,
        source_url=source_url,
    )
