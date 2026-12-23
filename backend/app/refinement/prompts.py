from __future__ import annotations

import json

from backend.app.refinement.base import SegmentInput

PROMPT_VERSION = "cleanup_v1"

CLEANUP_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["segments"],
    "additionalProperties": False,
}


def build_cleanup_prompt(segments: list[SegmentInput]) -> str:
    payload = [{"id": seg.id, "text": seg.text} for seg in segments]
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    return (
        "You are a strict transcript copy-editor. Clean the provided transcript segments "
        "and return JSON matching the required schema with the exact same segment IDs in "
        "the exact same order.\n\n"
        "STRICT RULES:\n"
        "- Do NOT summarize, condense, paraphrase away details, or shorten content.\n"
        "- Do NOT omit, delete, or drop any sentences, clauses, tangents, or asides.\n"
        "- Do NOT reorder segments or move ideas between segments.\n"
        "- Do NOT invent new facts or add commentary.\n"
        "- ONLY fix spelling, capitalization, punctuation, minor grammar, and obvious "
        "speech-recognition homophones while preserving every spoken point verbatim in spirit.\n"
        "- Preserve every input segment ID exactly once.\n"
        "- Do NOT call any tools, read files, or run shell commands. Return only JSON matching the schema.\n\n"
        f"INPUT SEGMENTS:\n{serialized}\n"
    )
