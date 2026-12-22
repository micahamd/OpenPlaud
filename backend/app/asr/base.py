"""Base types and abstract provider interface for OpenPlaud ASR engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Literal

import numpy as np

if TYPE_CHECKING:
    from backend.app.audio.vad import VADSegment

TimingSource = Literal["earlybird_stream", "vad_interpolated"]


@dataclass
class WordResult:
    """Single transcribed word with millisecond timing and confidence."""

    word: str
    start_ms: int
    end_ms: int
    confidence: float
    timing_source: TimingSource


@dataclass
class SegmentResult:
    """Single transcribed VAD segment containing word-level timings."""

    start_ms: int
    end_ms: int
    pause_before_ms: int
    text: str
    words: list[WordResult]


@dataclass
class TranscriptionResult:
    """Aggregate result returned by an ASRProvider."""

    engine: str
    segments: list[SegmentResult]
    total_duration_ms: int
    inference_seconds: float
    rtf: float


def interpolate_word_timings(
    text: str,
    start_ms: int,
    end_ms: int,
    confidence: float = 1.0,
    timing_source: TimingSource = "vad_interpolated",
) -> list[WordResult]:
    """Allocate word timings proportionally across [start_ms, end_ms] by character length.

    Produces contiguous, monotonic non-overlapping integer ranges covering
    [start_ms, max(start_ms, end_ms)], with the final word ending exactly at end_ms.
    """
    words = text.split()
    if not words:
        return []

    safe_end = max(start_ms, end_ms)
    duration = safe_end - start_ms
    weights = [max(len(w), 1) for w in words]
    total_weight = sum(weights)

    results: list[WordResult] = []
    cum_weight = 0
    prev_end = start_ms
    conf = float(confidence)
    last_idx = len(words) - 1

    for idx, (word, weight) in enumerate(zip(words, weights)):
        cum_weight += weight
        w_start = prev_end
        if idx == last_idx:
            w_end = safe_end
        else:
            raw_end = start_ms + int(round(duration * (cum_weight / total_weight)))
            w_end = max(w_start, min(safe_end, raw_end))
        results.append(
            WordResult(
                word=word,
                start_ms=w_start,
                end_ms=w_end,
                confidence=conf,
                timing_source=timing_source,
            )
        )
        prev_end = w_end

    return results


class ASRProvider(ABC):
    """Abstract base class for local and CLI-backed ASR engines."""

    engine_name: str

    @abstractmethod
    def transcribe_segments(
        self,
        samples_f32: np.ndarray,
        sr: int,
        vad_segments: list[VADSegment],
        progress_cb: Callable[[int, int, SegmentResult], None] | None = None,
    ) -> TranscriptionResult:
        """Transcribe the provided audio sliced by VAD segments."""
