from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from clip_librarian.jsonutil import extract_json_object
from clip_librarian.prompts import (
    SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM,
    chunk_user_prompt,
    diagram_refine_prompt,
    synthesis_user_prompt,
)


class GlimmerError(RuntimeError):
    pass


def is_context_overflow(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "exceed_context" in text or "exceeds the available context" in text


class GlimmerClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "sk-no-key-required",
        media_mode: str = "base64",
        timeout_s: float = 600.0,
        prefer_video: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.media_mode = media_mode
        self.timeout_s = timeout_s
        self.prefer_video = prefer_video

    def health(self) -> str:
        url = self.base_url
        parsed = urlparse(url if "://" in url else f"http://{url}")
        root = f"{parsed.scheme}://{parsed.netloc}"
        with httpx.Client(timeout=10.0) as client:
            try:
                response = client.get(f"{root}/v1/models", headers=self._headers())
                if response.status_code >= 400:
                    response = client.get(f"{root}/models", headers=self._headers())
                response.raise_for_status()
                return response.text[:500]
            except httpx.HTTPError as exc:
                raise GlimmerError(
                    f"Cannot reach Muse Glimmer at {self.base_url}: {exc}"
                ) from exc

    def analyze_chunk(
        self,
        *,
        filename: str,
        chunk_index: int,
        chunk_count: int,
        start_s: float,
        end_s: float,
        transcript_slice: str,
        video_path: Path,
        frame_paths: list[tuple[float, Path]] | None = None,
        reasoning_strength: str = "low",
    ) -> dict[str, Any]:
        prompt = chunk_user_prompt(
            filename=filename,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
            start_s=start_s,
            end_s=end_s,
            transcript_slice=transcript_slice,
        )
        if self.prefer_video:
            try:
                return self._complete_json(
                    system=SYSTEM_PROMPT,
                    content=[self._video_part(video_path), {"type": "text", "text": prompt}],
                    reasoning_strength=reasoning_strength,
                )
            except GlimmerError:
                self.prefer_video = False
        if not frame_paths:
            raise GlimmerError(
                "Video ingest failed and no fallback frames were provided."
            )
        last_error: GlimmerError | None = None
        frames = list(frame_paths)
        while frames:
            content: list[dict[str, Any]] = []
            for ts, frame in frames:
                content.append({"type": "text", "text": f"[frame @ {ts:.2f}s]"})
                content.append(self._image_part(frame))
            content.append({"type": "text", "text": prompt})
            try:
                return self._complete_json(
                    system=SYSTEM_PROMPT,
                    content=content,
                    reasoning_strength=reasoning_strength,
                )
            except GlimmerError as exc:
                last_error = exc
                if not is_context_overflow(exc) or len(frames) <= 1:
                    raise
                frames = frames[::2][: max(1, len(frames) // 2)] or frames[:1]
        raise last_error or GlimmerError("Glimmer returned no JSON for this chunk")

    def synthesize(
        self,
        *,
        filename: str,
        duration_s: float,
        chunk_notes: list[dict[str, Any]],
        reasoning_strength: str = "medium",
    ) -> dict[str, Any]:
        import json

        prompt = synthesis_user_prompt(
            filename=filename,
            duration_s=duration_s,
            chunk_notes=json.dumps(chunk_notes, ensure_ascii=False, indent=2),
        )
        return self._complete_json(
            system=SYNTHESIS_SYSTEM,
            content=prompt,
            reasoning_strength=reasoning_strength,
        )

    def refine_diagram(
        self,
        image_path: Path,
        timestamp_s: float,
        kind: str,
        title: str,
    ) -> dict[str, Any]:
        content = [
            self._image_part(image_path),
            {"type": "text", "text": diagram_refine_prompt(timestamp_s, kind, title)},
        ]
        return self._complete_json(
            system=SYSTEM_PROMPT,
            content=content,
            reasoning_strength="low",
        )

    def _complete_json(
        self,
        *,
        system: str,
        content: str | list[dict[str, Any]],
        reasoning_strength: str,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        last_error: Exception | None = None
        for use_json_mode in (True, False):
            try:
                text = self._chat(
                    messages,
                    reasoning_strength=reasoning_strength,
                    json_mode=use_json_mode,
                )
            except GlimmerError as exc:
                last_error = exc
                if use_json_mode and "HTTP 400" in str(exc):
                    continue
                raise
            try:
                return extract_json_object(text)
            except Exception as exc:  # noqa: BLE001 — retry without json_mode
                last_error = exc
                continue
        raise GlimmerError(f"Glimmer did not return usable JSON: {last_error}") from last_error

    def _chat(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_strength: str,
        json_mode: bool,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
            "top_p": 0.95,
            "max_tokens": 4096,
            "chat_template_kwargs": {"reasoning_strength": reasoning_strength},
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        url = self.base_url if self.base_url.endswith("/chat/completions") else (
            f"{self.base_url}/chat/completions"
        )
        last_status: httpx.HTTPStatusError | None = None
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                for attempt in range(8):
                    response = client.post(url, headers=self._headers(), json=payload)
                    if response.status_code == 503:
                        last_status = httpx.HTTPStatusError(
                            "503", request=response.request, response=response
                        )
                        response.close()
                        time.sleep(min(4 * (attempt + 1), 20))
                        continue
                    response.raise_for_status()
                    data = response.json()
                    break
                else:
                    detail = last_status.response.text[:800] if last_status else "503"
                    raise GlimmerError(f"Glimmer HTTP 503: {detail}")
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:800]
            raise GlimmerError(f"Glimmer HTTP {exc.response.status_code}: {detail}") from exc
        except httpx.HTTPError as exc:
            raise GlimmerError(f"Glimmer request failed: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise GlimmerError(f"empty choices from Glimmer: {data!r}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") in {"text", "output_text"}:
                    parts.append(str(part.get("text") or part.get("content") or ""))
                elif isinstance(part, str):
                    parts.append(part)
            content = "\n".join(parts)
        if not content:
            content = message.get("reasoning_content") or ""
        return str(content)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _video_part(self, path: Path) -> dict[str, Any]:
        url = self._media_url(path, mime="video/mp4")
        return {"type": "input_video", "input_video": {"url": url}}

    def _image_part(self, path: Path) -> dict[str, Any]:
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        url = self._media_url(path, mime=mime)
        return {"type": "image_url", "image_url": {"url": url}}

    def _media_url(self, path: Path, mime: str) -> str:
        resolved = path.resolve()
        if self.media_mode == "file":
            return resolved.as_uri()
        encoded = base64.b64encode(resolved.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
