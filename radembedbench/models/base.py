"""Abstract embedder interface. Phase-2 model wrappers subclass this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EmbedderInfo:
    """Static metadata required for reproducibility and license tracking."""

    name: str
    revision: str
    embedding_dim: int
    pooling: str
    image_size: int
    license: str
    source_url: str
    pretrained_on: str


class BaseEmbedder(ABC):
    """Frozen image embedder. Implementations must be deterministic in eval mode."""

    info: EmbedderInfo

    @abstractmethod
    def encode_images(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Return ``(N, D)`` float32 embedding matrix.

        Implementations MUST run under ``torch.no_grad()`` and ``model.eval()``.
        """

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray | None:
        """Optional text encoder for image-text models. Returns ``None`` for
        vision-only models like RAD-DINO."""
        return None
