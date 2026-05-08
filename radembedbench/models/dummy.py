"""Deterministic random-projection embedder used for smoke tests.

Maps any image to a fixed-dim embedding via a seeded random projection of the
flattened pixel vector. Useful to validate the Hydra/W&B/seed/CLI plumbing
without downloading any real foundation model.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from radembedbench.models.base import BaseEmbedder, EmbedderInfo


class DummyEmbedder(BaseEmbedder):
    """Random-projection embedder for smoke tests."""

    def __init__(
        self,
        embedding_dim: int = 128,
        seed: int = 0,
        name: str = "dummy",
    ) -> None:
        self.info = EmbedderInfo(
            name=name,
            revision="phase0-smoke",
            embedding_dim=embedding_dim,
            pooling="flatten+random_projection",
            image_size=224,
            license="MIT (synthetic)",
            source_url="local",
            pretrained_on="none",
        )
        self._rng = np.random.default_rng(seed)
        self._proj: np.ndarray | None = None
        self._embedding_dim = embedding_dim

    def encode_images(self, images: Sequence[np.ndarray]) -> np.ndarray:
        if not images:
            return np.zeros((0, self._embedding_dim), dtype=np.float32)
        flat = np.stack([np.asarray(img, dtype=np.float32).ravel() for img in images])
        if self._proj is None or self._proj.shape[0] != flat.shape[1]:
            self._proj = self._rng.standard_normal(
                size=(flat.shape[1], self._embedding_dim), dtype=np.float32
            ) / np.sqrt(flat.shape[1])
        return (flat @ self._proj).astype(np.float32)
