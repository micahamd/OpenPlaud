"""Plaintext transcript formatting and export filename sanitization."""

from __future__ import annotations

import re
from typing import Any, Literal

_ILLEGAL_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_COLLAPSE_WS_UNDERSCORE_RE = re.compile(r"[\s_]+")
_DEFAULT_FILENAME_STEM = "openplaud_transcript"
_MAX_STEM_LENGTH = 80


def sanitize_export_filename(title: str, ext: str = ".txt") -> str:
    """Return a safe Windows/HTTP filename with a capped stem length."""
    raw = str(title or "")
    cleaned = _ILLEGAL_FILENAME_CHARS_RE.sub("_", raw)
    cleaned = _COLLAPSE_WS_UNDERSCORE_RE.sub("_", cleaned)
    cleaned = cleaned.strip(". _")
    if len(cleaned) > _MAX_STEM_LENGTH:
        cleaned = cleaned[:_MAX_STEM_LENGTH].rstrip(". _")
    if not cleaned:
        cleaned = _DEFAULT_FILENAME_STEM
    normalized_ext = ext if (not ext or ext.startswith(".")) else f".{ext}"
    return f"{cleaned}{normalized_ext}"


def _format_mm_ss(ms: int) -> str:
    """Format milliseconds as M:SS or H:MM:SS, clamping negatives to 0."""
    total_seconds = max(0, int(ms) // 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


def _format_timestamp_tag(ms: int) -> str:
    """Format milliseconds as zero-padded [MM:SS] or [HH:MM:SS]."""
    total_seconds = max(0, int(ms) // 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{seconds:02d}]"
    return f"[{minutes:02d}:{seconds:02d}]"


def format_recording_plaintext(
    detail: dict[str, Any],
    *,
    version: Literal["active", "raw"] = "active",
    include_timestamps: bool = False,
) -> str:
    """Format a recording detail dictionary as strict plaintext."""
    if version not in ("active", "raw"):
        raise ValueError(f"Unsupported export version: {version!r}")

    active_revision = detail.get("active_revision")
    use_active = version == "active" and isinstance(active_revision, dict)

    if use_active:
        provider = active_revision.get("provider")
        version_label = "Edited" if provider == "manual" else "Polished"
        raw_seg_map = active_revision.get("segment_map")
        segment_map: dict[str, Any] = raw_seg_map if isinstance(raw_seg_map, dict) else {}
    else:
        version_label = "Raw"
        segment_map = {}

    title = str(detail.get("title") or "Untitled Recording")
    created_at = str(detail.get("created_at") or "")
    duration_ms = int(detail.get("total_duration_ms") or 0)

    header_lines = [
        f"Title: {title}",
        f"Date: {created_at}",
        f"Duration: {_format_mm_ss(duration_ms)}",
        f"Version: {version_label}",
    ]

    paragraphs: list[str] = []
    segments = detail.get("segments") or []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        seg_id = seg.get("id")
        raw_text = str(seg.get("raw_text") or "")
        if use_active and seg_id in segment_map and segment_map[seg_id] is not None:
            text = str(segment_map[seg_id])
        else:
            text = raw_text
        stripped = text.strip()
        if not stripped:
            continue
        if include_timestamps:
            start_ms = int(seg.get("start_ms") or 0)
            paragraphs.append(f"{_format_timestamp_tag(start_ms)} {stripped}")
        else:
            paragraphs.append(stripped)

    if paragraphs:
        body = "\n\n".join(paragraphs)
    else:
        if use_active:
            fallback = str(detail.get("active_text") or "").strip() or str(
                detail.get("raw_text") or ""
            ).strip()
        else:
            fallback = str(detail.get("raw_text") or "").strip()
        body = fallback if fallback else "(Empty transcript)"

    return "\n".join(header_lines) + "\n\n" + body + "\n"
