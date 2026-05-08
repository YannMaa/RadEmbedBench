"""Abstract extractor + on-disk artifact dataclass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from radembedbench.data.base import BaseDataset
from radembedbench.models.base import BaseEmbedder


@dataclass(frozen=True)
class EmbeddingArtifact:
    """Serialised embedding bundle. ``embeddings`` is ``(N, D)`` float32."""

    embeddings: np.ndarray
    sample_ids: list[str]
    model_info: Mapping[str, object]
    dataset_name: str
    split: str
    pooling: str
    l2_normalized: bool
    extras: Mapping[str, object] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            embeddings=self.embeddings,
            sample_ids=np.asarray(self.sample_ids),
            model_info=np.asarray([str(self.model_info)]),
            dataset_name=np.asarray([self.dataset_name]),
            split=np.asarray([self.split]),
            pooling=np.asarray([self.pooling]),
            l2_normalized=np.asarray([self.l2_normalized]),
        )


class EmbeddingExtractor(ABC):
    """Drives a ``BaseEmbedder`` over a ``BaseDataset`` and produces an artifact."""

    @abstractmethod
    def run(
        self,
        embedder: BaseEmbedder,
        dataset: BaseDataset,
        *,
        batch_size: int,
        l2_normalize: bool,
    ) -> EmbeddingArtifact: ...
