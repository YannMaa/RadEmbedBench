"""Abstract intrinsic-metric interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class MetricResult:
    """A single metric outcome with optional bootstrap CI."""

    name: str
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    extras: Mapping[str, object] = field(default_factory=dict)


class IntrinsicMetric(ABC):
    """Computes a scalar (or scalar-with-CI) score from embeddings."""

    name: str
    requires_labels: bool = False

    @abstractmethod
    def compute(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> MetricResult: ...
