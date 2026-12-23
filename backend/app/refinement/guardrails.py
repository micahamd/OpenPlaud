from __future__ import annotations

import re
from collections import Counter

from backend.app.refinement.base import SegmentInput

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "else",
        "so",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "from",
        "by",
        "with",
        "as",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "i",
        "me",
        "my",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "we",
        "us",
        "our",
        "they",
        "them",
        "their",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "uh",
        "uhh",
        "um",
        "umm",
        "hmm",
        "hm",
        "mm",
        "er",
        "erm",
        "ah",
        "ahh",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_content_words(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


def compute_retention_score(
    raw_segments: list[SegmentInput],
    refined_map: dict[str, str],
    threshold: float = 0.85,
) -> tuple[float, list[str]]:
    total_raw = 0
    total_matched = 0
    flagged_segment_ids: list[str] = []

    for segment in raw_segments:
        raw_words = normalize_content_words(segment.text)
        if not raw_words:
            continue

        refined_text = refined_map.get(segment.id, "")
        refined_counts = Counter(normalize_content_words(refined_text))
        raw_counts = Counter(raw_words)

        matched = sum(min(count, refined_counts[word]) for word, count in raw_counts.items())
        seg_total = sum(raw_counts.values())
        seg_score = matched / seg_total

        total_raw += seg_total
        total_matched += matched

        if seg_score < threshold:
            flagged_segment_ids.append(segment.id)

    overall_score = 1.0 if total_raw == 0 else total_matched / total_raw
    return overall_score, flagged_segment_ids
