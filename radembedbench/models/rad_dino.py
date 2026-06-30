"""RAD-DINO image encoder — Microsoft (Pérez-García et al. 2025).

Stub with correct metadata. Full encode_images() implementation is deferred
to HPC where model weights can be downloaded (requires HF gated access).

Model: microsoft/rad-dino
Architecture: ViT-L/14 (518×518) trained with DINO self-supervised learning
    on 838K radiology images across 7 imaging modalities.
Reference: https://arxiv.org/abs/2401.10815

HPC readiness: set environment variable HF_TOKEN and run on a node with internet
access to download the weights. Then switch model=rad_dino in the Hydra command.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from radembedbench.models.base import BaseEmbedder, EmbedderInfo

_HF_REPO = "microsoft/rad-dino"
_EMBEDDING_DIM = 768
_IMAGE_SIZE = 518


class RadDINOEmbedder(BaseEmbedder):
    """RAD-DINO ViT-L/14 image encoder stub.

    The EmbedderInfo is complete and accurate. encode_images() raises
    NotImplementedError until the HPC implementation is completed.
    """

    def __init__(
        self,
        revision: str = "main",
        device: str = "auto",
        batch_size: int = 32,
    ) -> None:
        self.info = EmbedderInfo(
            name="rad_dino",
            revision=revision,
            embedding_dim=_EMBEDDING_DIM,
            pooling="cls",
            image_size=_IMAGE_SIZE,
            license="MSR-LA — research only (verify against model card before publication)",
            source_url=f"https://huggingface.co/{_HF_REPO}",
            pretrained_on="838K radiology images (7 modalities, multi-center)",
        )
        self._device = device
        self._batch_size = batch_size

    def encode_images(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Full implementation pending HPC setup.

        To implement: load microsoft/rad-dino via transformers AutoModel,
        apply 518×518 resize + ImageNet normalization, extract CLS token.
        """
        raise NotImplementedError(
            "RAD-DINO encode_images() is not yet implemented. "
            "This stub is HPC-ready: to enable full encoding, implement this method "
            "using transformers.AutoModel.from_pretrained('microsoft/rad-dino'). "
            "Requires HF gated access (request at https://huggingface.co/microsoft/rad-dino)."
        )
