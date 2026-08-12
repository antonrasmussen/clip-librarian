from __future__ import annotations

import json
import re
from typing import Any

_SPECIAL = ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|begin_of_text|>")


def extract_json_object(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of model output (fences, reasoning, special tokens)."""
    if not text or not str(text).strip():
        raise ValueError("empty model output")
    cleaned = str(text)
    for token in _SPECIAL:
        cleaned = cleaned.replace(token, "")
    cleaned = cleaned.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object found in model output")
    return json.loads(cleaned[start : end + 1])


def as_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip() or default


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        item = value.strip()
        return [item] if item else []
    out: list[str] = []
    if isinstance(value, list):
        for item in value:
            text = as_str(item)
            if text:
                out.append(text)
    return out
