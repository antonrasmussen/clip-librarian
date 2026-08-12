from __future__ import annotations

import json
from pathlib import Path

from clip_librarian.ffmpeg_bin import parse_ffmpeg_probe, winget_ffmpeg_dirs
from clip_librarian.jsonutil import extract_json_object
from clip_librarian.models import Chapter, ClipAnalysis, Diagram, GlossaryEntry
from clip_librarian.video import (
    chunk_fps,
    chunk_ranges,
    format_timestamp,
    frame_seek_attempts,
    scene_windows,
)
from clip_librarian.wiki import WikiStore
from clip_librarian.youtube import is_youtube_url, parse_vtt, youtube_format_selector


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
    assert all(w.duration_s >= 8.0 - 1e-6 for w in windows)


def test_scene_windows_expands_tiny_eof_tail():
    windows = scene_windows([], duration_s=1228.5, pad_before_s=4, pad_after_s=12)
    assert windows[-1].end_s == 1228.5
    assert windows[-1].duration_s >= 8.0 - 1e-6
    assert windows[-1].start_s <= 1220.5 + 1e-6


def test_chunk_fps_caps_frames_for_small_context():
    assert chunk_fps(12, max_frames=8) == 0.6666
    assert chunk_fps(45, max_frames=8) == 0.1777
    # Formatted fps must stay under budget even after 4-decimal rounding.
    for duration in (12, 45, 60):
        fps = chunk_fps(duration, max_frames=8)
        assert float(f"{fps:.4f}") * duration <= 8 + 1e-9
    assert chunk_fps(2, max_frames=8) == 2.0


def test_frame_seek_attempts_only_sseof_near_eof():
    mid = frame_seek_attempts(120.0, duration_s=600.0)
    assert mid[0] == ["-ss", "120.000"]
    assert mid[1] == ["-ss", "119.750"]
    assert all(args[0] != "-sseof" for args in mid)

    near_end = frame_seek_attempts(599.5, duration_s=600.0)
    assert near_end[0][0] == "-ss"
    assert near_end[-1] == ["-sseof", "-0.20"]


def test_format_timestamp():
    assert format_timestamp(75) == "1:15"
    assert format_timestamp(3661) == "1:01:01"


def test_youtube_format_avoids_merge_without_ffmpeg():
    with_ff = youtube_format_selector(720, has_ffmpeg=True)
    without_ff = youtube_format_selector(720, has_ffmpeg=False)
    assert "+ba" in with_ff
    assert "+ba" not in without_ff
    assert "b[ext=mp4]" in without_ff


def test_winget_ffmpeg_dirs(tmp_path: Path):
    bin_dir = (
        tmp_path
        / "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
        / "ffmpeg-9.0-full_build"
        / "bin"
    )
    bin_dir.mkdir(parents=True)
    (bin_dir / "ffmpeg.exe").write_bytes(b"")
    (bin_dir / "ffprobe.exe").write_bytes(b"")
    assert winget_ffmpeg_dirs(tmp_path) == [bin_dir.resolve()]


def test_parse_ffmpeg_probe_banner():
    banner = """
Input #0, mov,mp4, from 'talk.mp4':
  Duration: 00:10:15.12, start: 0.000000, bitrate: 1234 kb/s
    Stream #0:0(und): Video: h264 (High) (avc1 / 0x31637661), yuv420p, 1920x1080, 1146 kb/s, 29.97 fps, 29.97 tbr
"""
    duration, width, height, fps = parse_ffmpeg_probe(banner)
    assert abs(duration - 615.12) < 0.01
    assert (width, height) == (1920, 1080)
    assert fps == 29.97


def test_is_youtube_url():
    assert is_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert is_youtube_url("https://youtu.be/dQw4w9WgXcQ")
    assert is_youtube_url("youtube.com/watch?v=dQw4w9WgXcQ")
    assert is_youtube_url("https://www.youtube.com/shorts/abcdef12345")
    assert not is_youtube_url("talk.mp4")
    assert not is_youtube_url("https://vimeo.com/123")
    assert not is_youtube_url("https://www.youtube.com/playlist?list=PLxxxx")


def test_parse_vtt(tmp_path: Path):
    vtt = tmp_path / "en.vtt"
    vtt.write_text(
        """WEBVTT

00:00:01.000 --> 00:00:04.000
Hello <b>world</b>

00:01:10.500 --> 00:01:12.000
Scaled attention
""",
        encoding="utf-8",
    )
    segments = parse_vtt(vtt)
    assert len(segments) == 2
    assert segments[0].start_s == 1.0
    assert segments[0].text == "Hello world"
    assert segments[1].start_s == 70.5
    assert "attention" in segments[1].text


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
        source_url="https://www.youtube.com/watch?v=example",
    )
    record = store.write(clip_id, analysis)
    index = (record.wiki_dir / "index.md").read_text(encoding="utf-8")
    assert "youtube.com/watch?v=example" in index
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
