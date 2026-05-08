"""Abstract retrieval-augmented reporting interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ReportingResult:
    pseudo_reports: Sequence[str]
    metrics: Mapping[str, float] = field(default_factory=dict)
    extras: Mapping[str, object] = field(default_factory=dict)


class BaseReportingProxy(ABC):
    """Generates pseudo-reports from retrieved nearest-neighbour reports."""

    name: str

    @abstractmethod
    def generate(
        self,
        query_ids: Sequence[str],
        retrieved_reports: Sequence[Sequence[str]],
    ) -> ReportingResult: ...
