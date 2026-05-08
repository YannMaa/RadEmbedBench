"""Abstract retrieval evaluator interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class RetrievalResult:
    metrics: Mapping[str, float]
    per_query: Mapping[str, Sequence[float]] = field(default_factory=dict)
    extras: Mapping[str, object] = field(default_factory=dict)


class BaseRetrievalEvaluator(ABC):
    """Computes Recall@k, nDCG, IRS, etc. given a query/index embedding split."""

    name: str

    @abstractmethod
    def evaluate(
        self,
        query_embeddings: np.ndarray,
        index_embeddings: np.ndarray,
        query_labels: np.ndarray | None = None,
        index_labels: np.ndarray | None = None,
    ) -> RetrievalResult: ...
