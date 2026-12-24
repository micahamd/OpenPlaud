from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SegmentInput:
    id: str
    text: str


@dataclass(frozen=True)
class RefinementResult:
    provider: str
    model_name: str
    prompt_version: str
    segment_map: dict[str, str]
    full_text: str
    retention_score: float
    flagged_segment_ids: list[str] = field(default_factory=list)


class RefinementProvider(ABC):
    @abstractmethod
    def refine(
        self,
        segments: list[SegmentInput],
        personal_dictionary: list[str] | None = None,
    ) -> RefinementResult:
        """Clean transcript segments while preserving all spoken content."""
