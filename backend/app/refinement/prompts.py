from __future__ import annotations

import json

from backend.app.refinement.base import SegmentInput

PROMPT_VERSION = "cleanup_v2"

POLISH_PROMPT_SUMMARY = (
    "Structure, reformat, and refine each paragraph to fix capitalization, punctuation, "
    "formatting, and overall flow while preserving the core meaning without omitting content.\n"
    "Remove all excess blank spaces and verbal filler words such as \"uh\", \"um\", \"hmm\", "
    "and similar hesitations.\n"
    "Make word substitutions only as a last resort when absolutely necessary to correct "
    "speech-recognition mishearings."
)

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
        f"{POLISH_PROMPT_SUMMARY}\n\n"
        "TECHNICAL CONTRACT:\n"
        "- Do NOT call any tools, read files, or run shell commands.\n"
        "- Return only JSON matching the schema.\n"
        "- Preserve every input segment ID exactly once in the same order.\n"
        "- Do NOT invent new facts or add commentary.\n\n"
        f"INPUT SEGMENTS:\n{serialized}\n"
    )
