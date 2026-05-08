"""Abstract base classes for radiology image datasets.

All concrete datasets must produce ``DatasetSample`` instances. Splits are
patient-level; subgroup metadata (sex, age, view, scanner) is required for
fairness analyses in Phase 2.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetSample:
    """A single image-level sample. Reports are optional (image-only datasets)."""

    sample_id: str
    image_path: Path
    labels: Mapping[str, int | float] = field(default_factory=dict)
    report: str | None = None
    subgroup: Mapping[str, str] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)


class BaseDataset(ABC):
    """Abstract dataset interface used by the embedding pipeline."""

    name: str
    split: str

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, index: int) -> DatasetSample: ...

    def __iter__(self) -> Iterator[DatasetSample]:
        for i in range(len(self)):
            yield self[i]

    @property
    @abstractmethod
    def label_names(self) -> Sequence[str]: ...

    @abstractmethod
    def manifest_hash(self) -> str:
        """Stable hash of (sample_ids, labels, split) for DVC tracking."""
