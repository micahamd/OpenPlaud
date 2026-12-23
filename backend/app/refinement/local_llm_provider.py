"""Transcript refinement provider backed by an OpenAI-compatible local LLM endpoint."""

from __future__ import annotations

import json
import re

import httpx

from backend.app.refinement.base import RefinementProvider, RefinementResult, SegmentInput
from backend.app.refinement.guardrails import compute_retention_score
from backend.app.refinement.prompts import PROMPT_VERSION, build_cleanup_prompt

_FENCE_OPEN_RE = re.compile(r"^```(?:json)?\s*\n?", flags=re.IGNORECASE)
_FENCE_CLOSE_RE = re.compile(r"\n?```\s*$")


def _strip_markdown_fences(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = _FENCE_OPEN_RE.sub("", text)
        text = _FENCE_CLOSE_RE.sub("", text)
    return text.strip()


class LocalLlmRefinementProvider(RefinementProvider):
    """Refines transcript segments via a local OpenAI-compatible /v1/chat/completions API."""

    provider = "local_llm"
    prompt_version = PROMPT_VERSION

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.timeout_s = float(timeout_s)

    def refine(self, segments: list[SegmentInput]) -> RefinementResult:
        if not self.model:
            raise ValueError(
                "Local LLM model is not configured yet. Configure a local model name "
                "in Settings or switch Polish with AI to Google or Stub."
            )

        if not segments:
            return RefinementResult(
                provider=self.provider,
                model_name=self.model,
                prompt_version=self.prompt_version,
                segment_map={},
                full_text="",
                retention_score=1.0,
                flagged_segment_ids=[],
            )

        url = f"{self.base_url.rstrip('/')}/v1/chat/completions"
        try:
            response = httpx.post(
                url,
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": build_cleanup_prompt(segments)}],
                    "response_format": {"type": "json_object"},
                },
                timeout=self.timeout_s,
            )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Local LLM request failed: {exc}") from exc

        if response.status_code < 200 or response.status_code >= 300:
            snippet = response.text.strip()[:500]
            raise RuntimeError(
                f"Local LLM returned HTTP {response.status_code}: {snippet}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError("Local LLM returned non-JSON HTTP response body") from exc

        try:
            raw_content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Local LLM response missing choices[0].message.content") from exc

        if not isinstance(raw_content, str):
            raise RuntimeError("Local LLM message content is not a string")

        cleaned_content = _strip_markdown_fences(raw_content)
        try:
            parsed = json.loads(cleaned_content)
        except json.JSONDecodeError as exc:
            snippet = cleaned_content[:300]
            raise RuntimeError(f"Local LLM content is not valid JSON: {snippet}") from exc

        if not isinstance(parsed, dict) or not isinstance(parsed.get("segments"), list):
            raise RuntimeError("Local LLM JSON output missing 'segments' list")

        returned: dict[str, str] = {}
        for item in parsed["segments"]:
            if not isinstance(item, dict):
                continue
            if "id" in item and "text" in item and item["text"] is not None:
                returned[str(item["id"])] = str(item["text"]).strip()

        segment_map: dict[str, str] = {}
        for seg in segments:
            cleaned = returned.get(seg.id, "").strip()
            segment_map[seg.id] = cleaned if cleaned else seg.text

        full_text = "\n\n".join(
            cleaned
            for seg in segments
            if (cleaned := segment_map[seg.id].strip())
        )
        retention_score, flagged_segment_ids = compute_retention_score(segments, segment_map)

        return RefinementResult(
            provider=self.provider,
            model_name=self.model,
            prompt_version=self.prompt_version,
            segment_map=segment_map,
            full_text=full_text,
            retention_score=retention_score,
            flagged_segment_ids=flagged_segment_ids,
        )
