from __future__ import annotations

SYSTEM_PROMPT = """You are Clip Librarian, a local archivist for lectures, tutorials, and meetings.

You see video frames (slides, whiteboards, UI, diagrams, people). You do not hear audio unless a transcript is provided. Prefer visual structure (slide titles, diagrams, scene changes) and use the transcript to name concepts precisely.

Rules:
- Timestamps must be absolute times in the original recording, in seconds.
- Invent nothing you cannot justify from the visuals or transcript.
- If a slide or whiteboard is readable, copy the important text into text_in_frame.
- Return ONLY a JSON object. No markdown, no preamble.
"""

SYNTHESIS_SYSTEM = """You are Clip Librarian merging per-chunk notes into one archive for a single recording.

Deduplicate chapters, merge glossary terms, keep the best diagram entries, and write a tight overview. Timestamps stay in seconds and must remain absolute. Return ONLY a JSON object.
"""


def chunk_user_prompt(
    *,
    filename: str,
    chunk_index: int,
    chunk_count: int,
    start_s: float,
    end_s: float,
    transcript_slice: str,
) -> str:
    transcript = transcript_slice.strip() or "(no transcript for this span)"
    return f"""This is visual chunk {chunk_index}/{chunk_count} of "{filename}".
Original-video time range: {start_s:.2f}–{end_s:.2f} seconds.
Every timestamp you output must be absolute in the original video (not 0-based inside the chunk).

Transcript for this span:
{transcript}

Return JSON with this shape:
{{
  "chunk_title": "short title",
  "summary": "3-6 sentences covering what is taught or decided",
  "chapters": [
    {{
      "title": "string",
      "start_s": 0.0,
      "end_s": 0.0,
      "summary": "string",
      "key_points": ["string"]
    }}
  ],
  "diagrams": [
    {{
      "timestamp_s": 0.0,
      "title": "string",
      "kind": "slide|whiteboard|chart|screenshot|other",
      "description": "what the figure is arguing",
      "text_in_frame": "readable text / labels"
    }}
  ],
  "glossary": [
    {{"term": "string", "definition": "string"}}
  ],
  "notable_quotes": ["short verbatim lines if clearly readable or in the transcript"]
}}
"""


def synthesis_user_prompt(*, filename: str, duration_s: float, chunk_notes: str) -> str:
    return f"""Recording: "{filename}" ({duration_s:.1f} seconds).

Per-chunk notes (JSON array):
{chunk_notes}

Merge into one archive:
{{
  "title": "human title for the recording",
  "overview": "1-2 paragraph abstract",
  "chapters": [
    {{
      "title": "string",
      "start_s": 0.0,
      "end_s": 0.0,
      "summary": "string",
      "key_points": ["string"]
    }}
  ],
  "diagrams": [
    {{
      "timestamp_s": 0.0,
      "title": "string",
      "kind": "slide|whiteboard|chart|screenshot|other",
      "description": "string",
      "text_in_frame": "string"
    }}
  ],
  "glossary": [
    {{"term": "string", "definition": "string"}}
  ],
  "notable_quotes": ["string"]
}}
"""


def diagram_refine_prompt(timestamp_s: float, kind: str, title: str) -> str:
    return (
        f"This still is from {timestamp_s:.1f}s in a recording. "
        f"Suspected type: {kind or 'unknown'}; working title: {title or 'untitled'}.\n"
        "Transcribe readable text (slide bullets, axis labels, handwriting) and describe the figure. "
        "Return ONLY JSON: "
        '{"title": str, "kind": "slide|whiteboard|chart|screenshot|other", '
        '"description": str, "text_in_frame": str}'
    )
