"""Tiny synthetic dataset for smoke testing the pipeline.

Generates ``n_samples`` random RGB images in-memory. Replaced in Phase 2 by
real CXR loaders (MIMIC-CXR, CheXpert, ChestX-ray14, ...).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from radembedbench.data.base import BaseDataset, DatasetSample


class DummyImageDataset(BaseDataset):
    """In-memory random-image dataset with configurable size and label count."""

    def __init__(
        self,
        n_samples: int = 16,
        image_size: int = 32,
        n_classes: int = 4,
        split: str = "train",
        seed: int = 0,
        name: str = "dummy",
    ) -> None:
        self.name = name
        self.split = split
        self._n_samples = n_samples
        self._image_size = image_size
        self._n_classes = n_classes
        self._seed = seed
        rng = np.random.default_rng(seed)
        self._images = rng.integers(
            0, 256, size=(n_samples, image_size, image_size, 3), dtype=np.uint8
        )
        self._labels = rng.integers(0, n_classes, size=(n_samples,))

    def __len__(self) -> int:
        return self._n_samples

    def __getitem__(self, index: int) -> DatasetSample:
        return DatasetSample(
            sample_id=f"dummy-{self.split}-{index:05d}",
            image_path=Path(f"<in-memory>/{self.split}/{index}"),
            labels={"class": int(self._labels[index])},
            subgroup={"view": "PA", "sex": "U"},
            extra={"image": self._images[index]},
        )

    @property
    def label_names(self) -> Sequence[str]:
        return [f"class_{i}" for i in range(self._n_classes)]

    def manifest_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.name.encode())
        h.update(self.split.encode())
        h.update(self._labels.tobytes())
        h.update(
            np.asarray([self._n_samples, self._image_size, self._n_classes, self._seed]).tobytes()
        )
        return h.hexdigest()[:16]
