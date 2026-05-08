"""Abstract probe interface for frozen-feature downstream evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ProbeResult:
    """Per-class and aggregated metrics for a fitted probe."""

    metrics: Mapping[str, float]
    per_class: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    extras: Mapping[str, object] = field(default_factory=dict)


class BaseProbe(ABC):
    """Frozen-feature probe. Subclasses implement linear / MLP / kNN / LoRA."""

    name: str

    @abstractmethod
    def fit(
        self,
        embeddings_train: np.ndarray,
        labels_train: np.ndarray,
        *,
        seed: int,
    ) -> None: ...

    @abstractmethod
    def evaluate(
        self,
        embeddings_test: np.ndarray,
        labels_test: np.ndarray,
    ) -> ProbeResult: ...
