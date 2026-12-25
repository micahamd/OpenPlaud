"""Transcript refinement provider backed by an OpenAI-compatible local LLM endpoint."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import Any

import httpx

from backend.app.refinement.base import RefinementProvider, RefinementResult, SegmentInput
from backend.app.refinement.guardrails import compute_retention_score
from backend.app.refinement.prompts import (
    CLEANUP_JSON_SCHEMA,
    PROMPT_VERSION,
    build_cleanup_prompt,
)

_FENCE_OPEN_RE = re.compile(r"^```(?:json)?\s*\n?", flags=re.IGNORECASE)
_FENCE_CLOSE_RE = re.compile(r"\n?```\s*$")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", flags=re.IGNORECASE)
_THINK_LEADING_CLOSE_RE = re.compile(r"^\s*</think>\s*", flags=re.IGNORECASE)
_SIZE_TOKEN_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([KMGT]?B)$", flags=re.IGNORECASE)


def _format_size_label(size_bytes: int) -> str:
    if size_bytes <= 0:
        return ""
    if size_bytes >= 1_000_000_000:
        return f"{size_bytes / 1_000_000_000:.1f} GB"
    return f"{round(size_bytes / 1_000_000)} MB"


def _parse_size_bytes(size_str: str) -> int:
    match = _SIZE_TOKEN_RE.match(size_str.strip())
    if not match:
        return 0
    val = float(match.group(1))
    unit = match.group(2).upper()
    multipliers = {
        "B": 1,
        "KB": 1_000,
        "MB": 1_000_000,
        "GB": 1_000_000_000,
        "TB": 1_000_000_000_000,
    }
    return int(round(val * multipliers.get(unit, 1)))


def list_ollama_models(
    base_url: str = "http://127.0.0.1:11434",
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    """List installed Ollama models via HTTP /api/tags with `ollama list` CLI fallback."""
    cleaned_url = base_url.rstrip("/")
    tags_url = f"{cleaned_url}/api/tags"

    try:
        resp = httpx.get(tags_url, timeout=timeout_s)
        if 200 <= resp.status_code < 300:
            data = resp.json()
            raw_models = data.get("models", []) if isinstance(data, dict) else []
            models: list[dict[str, Any]] = []
            for item in raw_models:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or item.get("model") or "").strip()
                if not name:
                    continue
                size_bytes = int(item.get("size") or 0)
                size_label = _format_size_label(size_bytes)
                label = f"{name} ({size_label})" if size_label else name
                models.append(
                    {
                        "id": name,
                        "label": label,
                        "size_bytes": size_bytes,
                        "is_embedding": "embed" in name.lower(),
                    }
                )
            return {
                "running": True,
                "source": "http",
                "base_url": cleaned_url,
                "models": models,
                "error": None,
            }
        http_error = f"HTTP {resp.status_code}: {resp.text.strip()[:200]}"
    except (httpx.HTTPError, ValueError) as exc:
        http_error = str(exc)

    ollama_exe = shutil.which("ollama")
    if not ollama_exe:
        return {
            "running": False,
            "source": "none",
            "base_url": cleaned_url,
            "models": [],
            "error": http_error or "ollama executable not found",
        }

    try:
        proc = subprocess.run(
            [ollama_exe, "list"],
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "running": False,
            "source": "none",
            "base_url": cleaned_url,
            "models": [],
            "error": str(exc),
        }

    if proc.returncode != 0:
        err_text = (proc.stderr or proc.stdout or "").strip()[:300] or f"exit code {proc.returncode}"
        return {
            "running": False,
            "source": "none",
            "base_url": cleaned_url,
            "models": [],
            "error": err_text,
        }

    models = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line or line.upper().startswith("NAME "):
            continue
        parts = line.split()
        if not parts:
            continue
        name = parts[0]
        size_bytes = 0
        if len(parts) >= 4:
            size_candidate = f"{parts[2]} {parts[3]}"
            size_bytes = _parse_size_bytes(size_candidate)
        elif len(parts) >= 3:
            size_bytes = _parse_size_bytes(parts[2])
        size_label = _format_size_label(size_bytes)
        label = f"{name} ({size_label})" if size_label else name
        models.append(
            {
                "id": name,
                "label": label,
                "size_bytes": size_bytes,
                "is_embedding": "embed" in name.lower(),
            }
        )

    return {
        "running": False,
        "source": "cli",
        "base_url": cleaned_url,
        "models": models,
        "error": None,
    }


def _strip_thinking_tags(content: str) -> str:
    text = _THINK_BLOCK_RE.sub("", content)
    open_match = _THINK_OPEN_RE.search(text)
    if open_match is not None:
        prefix = text[: open_match.start()].strip()
        text = prefix if prefix else ""
    text = _THINK_LEADING_CLOSE_RE.sub("", text)
    return text.strip()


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
        timeout_s: float = 180.0,
        thinking_enabled: bool = False,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.timeout_s = float(timeout_s)
        self.thinking_enabled = bool(thinking_enabled)

    def refine(
        self,
        segments: list[SegmentInput],
        personal_dictionary: list[str] | None = None,
    ) -> RefinementResult:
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
        messages = [
            {
                "role": "user",
                "content": build_cleanup_prompt(
                    segments,
                    personal_dictionary=personal_dictionary,
                ),
            }
        ]
        try:
            response = httpx.post(
                url,
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.15,
                    "top_p": 0.90,
                    "think": self.thinking_enabled,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "openplaud_cleanup",
                            "strict": True,
                            "schema": CLEANUP_JSON_SCHEMA,
                        },
                    },
                },
                timeout=self.timeout_s,
            )
            if response.status_code in (400, 422):
                response = httpx.post(
                    url,
                    json={
                        "model": self.model,
                        "messages": messages,
                        "temperature": 0.15,
                        "top_p": 0.90,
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

        cleaned_content = _strip_markdown_fences(_strip_thinking_tags(raw_content))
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
