from __future__ import annotations

from pathlib import Path

from clip_librarian.models import TranscriptSegment


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401

        return True
    except ImportError:
        return False


def transcribe(path: Path, model_size: str = "base.en") -> list[TranscriptSegment]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. pip install faster-whisper "
            "or uncheck Whisper in the UI."
        ) from exc

    model = WhisperModel(model_size, device="auto", compute_type="default")
    segments, _info = model.transcribe(str(path), vad_filter=True)
    out: list[TranscriptSegment] = []
    for seg in segments:
        text = (seg.text or "").strip()
        if text:
            out.append(
                TranscriptSegment(
                    start_s=float(seg.start or 0.0),
                    end_s=float(seg.end or 0.0),
                    text=text,
                )
            )
    return out


def slice_transcript(
    segments: list[TranscriptSegment],
    start_s: float,
    end_s: float,
) -> str:
    lines: list[str] = []
    for seg in segments:
        if seg.end_s < start_s or seg.start_s > end_s:
            continue
        lines.append(f"[{_ts(seg.start_s)}–{_ts(seg.end_s)}] {seg.text}")
    return "\n".join(lines)


def full_transcript(segments: list[TranscriptSegment]) -> str:
    return "\n".join(f"[{_ts(s.start_s)}] {s.text}" for s in segments)


def _ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
