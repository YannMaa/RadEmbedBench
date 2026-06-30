"""MedImageInsight image encoder — Microsoft (Codella et al. 2024).

Stub with correct metadata. Full encode_images() implementation is deferred
to HPC where model weights and dependencies can be set up.

Model: Distributed via Azure AI Services / Hugging Face (verify current access path).
Architecture: EfficientNet-based multi-modal foundation model trained on 1M+
    radiology images with associated reports across multiple modalities.
Reference: https://arxiv.org/abs/2405.16130

HPC readiness: consult the model card for current distribution channel and
authentication requirements before implementing encode_images().
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from radembedbench.models.base import BaseEmbedder, EmbedderInfo

_EMBEDDING_DIM = 512
_IMAGE_SIZE = 224


class MedImageInsightEmbedder(BaseEmbedder):
    """MedImageInsight image encoder stub.

    The EmbedderInfo is complete and accurate. encode_images() raises
    NotImplementedError until the HPC implementation is completed.
    """

    def __init__(
        self,
        revision: str = "main",
        device: str = "auto",
        batch_size: int = 64,
    ) -> None:
        self.info = EmbedderInfo(
            name="medimageinsight",
            revision=revision,
            embedding_dim=_EMBEDDING_DIM,
            pooling="cls",
            image_size=_IMAGE_SIZE,
            license="Microsoft Research License — verify current terms before publication",
            source_url="https://huggingface.co/microsoft/MedImageInsight",
            pretrained_on="1M+ radiology images with paired reports (multi-modality)",
        )
        self._device = device
        self._batch_size = batch_size

    def encode_images(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Full implementation pending HPC setup and license confirmation.

        To implement: load microsoft/MedImageInsight, apply model-specific
        preprocessing (224×224 input), extract CLS embeddings.
        Consult https://github.com/microsoft/MedImageInsight for current API.
        """
        raise NotImplementedError(
            "MedImageInsight encode_images() is not yet implemented. "
            "This stub is HPC-ready. Implement using the official distribution "
            "channel (verify current access path at https://aka.ms/medimageinsight). "
            "License confirmation required before publication."
        )
