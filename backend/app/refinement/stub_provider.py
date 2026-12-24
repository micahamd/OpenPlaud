from __future__ import annotations

import re

from backend.app.refinement.base import RefinementProvider, RefinementResult, SegmentInput
from backend.app.refinement.guardrails import compute_retention_score

_WHITESPACE_RE = re.compile(r"\s+")
_I_CONTRACTION_RE = re.compile(r"\bi('(m|ve|ll|d))\b")
_STANDALONE_I_RE = re.compile(r"(?<![A-Za-z0-9_'’])i(?![A-Za-z0-9_'’])")


def _clean_segment_text(text: str) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if not cleaned:
        return ""

    cleaned = _I_CONTRACTION_RE.sub(r"I\1", cleaned)
    cleaned = _STANDALONE_I_RE.sub("I", cleaned)

    for idx, ch in enumerate(cleaned):
        if ch.isalpha():
            cleaned = cleaned[:idx] + ch.upper() + cleaned[idx + 1 :]
            break

    if cleaned[-1] not in ".!?":
        cleaned = f"{cleaned}."

    return cleaned


class DeterministicStubRefinementProvider(RefinementProvider):
    provider = "stub"
    model_name = "deterministic_stub_v1"
    prompt_version = "stub_v1"

    def refine(
        self,
        segments: list[SegmentInput],
        personal_dictionary: list[str] | None = None,
    ) -> RefinementResult:
        del personal_dictionary
        segment_map: dict[str, str] = {}
        non_empty_parts: list[str] = []

        for segment in segments:
            cleaned = _clean_segment_text(segment.text)
            segment_map[segment.id] = cleaned
            if cleaned:
                non_empty_parts.append(cleaned)

        full_text = "\n\n".join(non_empty_parts)
        retention_score, flagged_segment_ids = compute_retention_score(segments, segment_map)

        return RefinementResult(
            provider=self.provider,
            model_name=self.model_name,
            prompt_version=self.prompt_version,
            segment_map=segment_map,
            full_text=full_text,
            retention_score=retention_score,
            flagged_segment_ids=flagged_segment_ids,
        )
