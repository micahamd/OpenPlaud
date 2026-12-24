from __future__ import annotations

import json
import re
import unicodedata

from backend.app.refinement.base import SegmentInput

PROMPT_VERSION = "cleanup_v2"
PERSONAL_DICTIONARY_MAX_TERMS = 100
PERSONAL_DICTIONARY_MAX_TERM_LENGTH = 80
_PERSONAL_DICTIONARY_SPLIT_RE = re.compile(r"[\r\n,]+")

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


def parse_personal_dictionary(raw: str | None) -> list[str]:
    if not raw:
        return []
    terms: list[str] = []
    seen_lower: set[str] = set()
    for part in _PERSONAL_DICTIONARY_SPLIT_RE.split(raw):
        cleaned = "".join(
            ch for ch in part if not unicodedata.category(ch).startswith("C")
        ).strip()
        if not cleaned or len(cleaned) > PERSONAL_DICTIONARY_MAX_TERM_LENGTH:
            continue
        key = cleaned.lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)
        terms.append(cleaned)
        if len(terms) >= PERSONAL_DICTIONARY_MAX_TERMS:
            break
    return terms


def serialize_personal_dictionary(raw: str | None) -> str:
    return "\n".join(parse_personal_dictionary(raw))


def build_cleanup_prompt(
    segments: list[SegmentInput],
    personal_dictionary: list[str] | None = None,
) -> str:
    payload = [{"id": seg.id, "text": seg.text} for seg in segments]
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    cleaned_terms = [
        term.strip()
        for term in (personal_dictionary or [])
        if isinstance(term, str) and term.strip()
    ]
    dictionary_section = ""
    if cleaned_terms:
        bullets = "\n".join(f"- {term}" for term in cleaned_terms)
        dictionary_section = (
            "PERSONAL DICTIONARY (prefer these exact spellings for matching names, "
            "terms, or acronyms when clearly intended in context):\n"
            f"{bullets}\n\n"
        )
    return (
        f"{POLISH_PROMPT_SUMMARY}\n\n"
        "TECHNICAL CONTRACT:\n"
        "- Do NOT call any tools, read files, or run shell commands.\n"
        "- Return only JSON matching the schema.\n"
        "- Preserve every input segment ID exactly once in the same order.\n"
        "- Preserve any leading bracketed title markers such as [Title] unchanged.\n"
        "- Do NOT invent new facts or add commentary.\n\n"
        f"{dictionary_section}"
        f"INPUT SEGMENTS:\n{serialized}\n"
    )
