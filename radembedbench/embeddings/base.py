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
    """Serialised embedding bundle. ``embeddings`` is ``(N, D)`` float32.

    ``labels``, when present, is always ``(N, len(label_names))`` float32 —
    a one-hot row for single-label datasets (e.g. CheXpert/CBMIR) or a
    multi-hot row for multi-label datasets (e.g. MedFMC ChestDR), aligned to
    ``label_names``. Downstream consumers project as needed:
    ``labels.argmax(axis=1)`` for a single-label integer class array, or the
    matrix as-is for multi-label targets. ``patient_ids`` supports
    patient-disjoint few-shot sampling (MedFMC) and is always the same
    length as ``embeddings``, falling back to ``sample_id`` when a dataset
    has no real patient grouping.
    """

    embeddings: np.ndarray
    sample_ids: list[str]
    model_info: Mapping[str, object]
    dataset_name: str
    split: str
    pooling: str
    l2_normalized: bool
    labels: np.ndarray | None = None
    patient_ids: list[str] | None = None
    label_names: list[str] | None = None
    extras: Mapping[str, object] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "embeddings": self.embeddings,
            "sample_ids": np.asarray(self.sample_ids),
            "model_info": np.asarray([str(self.model_info)]),
            "dataset_name": np.asarray([self.dataset_name]),
            "split": np.asarray([self.split]),
            "pooling": np.asarray([self.pooling]),
            "l2_normalized": np.asarray([self.l2_normalized]),
        }
        if self.labels is not None:
            payload["labels"] = np.asarray(self.labels, dtype=np.float32)
        if self.patient_ids is not None:
            payload["patient_ids"] = np.asarray(self.patient_ids)
        if self.label_names is not None:
            payload["label_names"] = np.asarray(self.label_names)
        np.savez_compressed(path, **payload)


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
