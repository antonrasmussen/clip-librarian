from __future__ import annotations

import json
from pathlib import Path

from clip_librarian.jsonutil import extract_json_object
from clip_librarian.models import Chapter, ClipAnalysis, Diagram, GlossaryEntry
from clip_librarian.video import chunk_ranges, format_timestamp, scene_windows
from clip_librarian.wiki import WikiStore


def test_extract_json_strips_fences_and_special_tokens():
    blob = """<|start|>assistant to=self<|message|>thinking<|eom|>
```json
{"title": "Lecture 1", "overview": "ok"}
```
<|eot|>"""
    assert extract_json_object(blob) == {"title": "Lecture 1", "overview": "ok"}


def test_chunk_ranges_cover_duration():
    ranges = chunk_ranges(100, chunk_s=45, overlap_s=5)
    assert ranges[0].start_s == 0
    assert ranges[-1].end_s == 100
    assert all(r.duration_s <= 45.01 for r in ranges)
    assert len(ranges) >= 3


def test_chunk_ranges_max_chunks():
    ranges = chunk_ranges(600, chunk_s=45, max_chunks=2)
    assert len(ranges) == 2


def test_scene_windows_merge_and_cap():
    windows = scene_windows(
        [1, 2, 40, 80, 120, 200],
        duration_s=240,
        pad_before_s=4,
        pad_after_s=12,
        max_windows=4,
    )
    assert windows
    assert len(windows) <= 4
    assert windows[0].start_s == 0.0
    assert windows[-1].end_s <= 240


def test_format_timestamp():
    assert format_timestamp(75) == "1:15"
    assert format_timestamp(3661) == "1:01:01"


def test_wiki_write_and_search(tmp_path: Path):
    store = WikiStore(tmp_path / "wiki", tmp_path / "index.sqlite")
    clip_id = store.new_clip_id("attention-is-all-you-need.mp4")
    analysis = ClipAnalysis(
        title="Attention Is All You Need",
        overview="The transformer replaces recurrence with self-attention.",
        source_name="attention-is-all-you-need.mp4",
        duration_s=1200,
        chapters=[
            Chapter(
                title="Scaled dot-product attention",
                start_s=120,
                end_s=240,
                summary="QK^T / sqrt(d) then softmax.",
                key_points=["Multi-head attention"],
            )
        ],
        diagrams=[
            Diagram(
                timestamp_s=130,
                title="Attention diagram",
                kind="slide",
                description="Q, K, V boxes",
                text_in_frame="Attention(Q, K, V)",
            )
        ],
        glossary=[GlossaryEntry(term="self-attention", definition="Tokens attend to each other.")],
        notable_quotes=["Attention is all you need."],
        transcript="[02:00] scaled dot product attention",
        mode="dry",
    )
    record = store.write(clip_id, analysis)
    assert (record.wiki_dir / "index.md").exists()
    assert (record.wiki_dir / "glossary.md").exists()
    assert (record.wiki_dir / "transcript.md").exists()
    chapters = list((record.wiki_dir / "chapters").glob("*.md"))
    assert chapters
    meta = json.loads((record.wiki_dir / "_meta.json").read_text(encoding="utf-8"))
    assert meta["title"] == "Attention Is All You Need"

    hits = store.search("self-attention")
    assert hits
    assert any("glossary" in h["path"] or "self-attention" in h["snippet"].lower() for h in hits)

    clips = store.list_clips()
    assert clips[0]["clip_id"] == clip_id
