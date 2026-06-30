"""BiomedCLIP image encoder — Microsoft (Zhang et al. 2023).

Pilot model for Phase 2 reproduction benchmark. Fully implemented and HPC-ready.

Model: microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
Architecture: ViT-B/16 trained on 15M biomedical image-text pairs from PubMed.
Reference: https://arxiv.org/abs/2209.01444

Dependencies (installed via `uv sync --extra medvlm`):
    open_clip_torch >= 2.24
    timm >= 0.9
    transformers >= 4.40

Usage:
    model = BiomedCLIPEmbedder()
    embeddings = model.encode_images(pil_images)  # (N, 512) float32
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from radembedbench.models.base import BaseEmbedder, EmbedderInfo

if TYPE_CHECKING:
    pass

# Hugging Face repo identifier — pinned for reproducibility.
_HF_REPO = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
_EMBEDDING_DIM = 512
_IMAGE_SIZE = 224


class BiomedCLIPEmbedder(BaseEmbedder):
    """BiomedCLIP ViT-B/16 image encoder (frozen, evaluation mode).

    Returns L2-un-normalized float32 embeddings — the caller is responsible
    for applying the correct preprocessing pipeline
    (radembedbench.preprocessing.Pipeline.RETRIEVAL for CBMIR,
    radembedbench.preprocessing.Pipeline.GEOMETRY for intrinsic metrics).
    """

    def __init__(
        self,
        revision: str = "main",
        device: str = "auto",
        batch_size: int = 64,
    ) -> None:
        """
        Args:
            revision: Git commit hash or tag for the HF model.
            device: 'auto' selects CUDA if available, then MPS, then CPU.
            batch_size: Number of images to process per forward pass.
        """
        self.info = EmbedderInfo(
            name="biomedclip",
            revision=revision,
            embedding_dim=_EMBEDDING_DIM,
            pooling="cls",
            image_size=_IMAGE_SIZE,
            license="MIT (verify against current model card before publication)",
            source_url=f"https://huggingface.co/{_HF_REPO}",
            pretrained_on="15M biomedical image-text pairs from PubMed Central",
        )
        self._batch_size = batch_size
        self._device: str = self._resolve_device(device)
        self._model = None
        self._preprocess = None

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Select the best available device if 'auto' is specified."""
        if device != "auto":
            return device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            # MPS (Apple Silicon) — prefer for local Mac development.
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _load_model(self) -> None:
        """Lazy-load the BiomedCLIP model on first encode call.

        Deferred loading avoids downloading model weights during unit tests
        or config validation. Only triggered when encode_images() is called.
        """
        import open_clip

        # BiomedCLIP uses the 'hf-hub:' prefix to load from Hugging Face.
        model, _, preprocess = open_clip.create_model_and_transforms(
            f"hf-hub:{_HF_REPO}"
        )
        model.eval()
        model.to(self._device)
        self._model = model
        self._preprocess = preprocess

    def encode_images(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Encode a sequence of images to BiomedCLIP embeddings.

        Args:
            images: Sequence of H×W×3 uint8 or float32 numpy arrays or PIL Images.
                    Images are preprocessed to 224×224 with ImageNet normalization.

        Returns:
            (N, 512) float32 numpy array of un-normalized CLS token embeddings.
        """
        import torch
        from PIL import Image as PILImage

        if len(images) == 0:
            return np.zeros((0, _EMBEDDING_DIM), dtype=np.float32)

        if self._model is None:
            self._load_model()

        all_embeddings: list[np.ndarray] = []

        # Process in batches to avoid OOM on large datasets.
        for start in range(0, len(images), self._batch_size):
            batch = list(images[start : start + self._batch_size])

            # Convert numpy arrays to PIL Images if needed (required by open_clip transforms).
            pil_batch = []
            for img in batch:
                if isinstance(img, np.ndarray):
                    pil_batch.append(PILImage.fromarray(img.astype(np.uint8)))
                else:
                    pil_batch.append(img)  # Already PIL

            # Apply BiomedCLIP's preprocessing (resize + normalize).
            tensor_batch = torch.stack([self._preprocess(img) for img in pil_batch])
            tensor_batch = tensor_batch.to(self._device)

            with torch.no_grad():
                features = self._model.encode_image(tensor_batch)
                # Return raw (un-normalized) CLS features for flexible downstream use.
                emb_np = features.cpu().numpy().astype(np.float32)
            all_embeddings.append(emb_np)

        return np.concatenate(all_embeddings, axis=0)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray | None:
        """Encode text prompts using the BiomedCLIP text encoder.

        Args:
            texts: Sequence of text strings to encode.

        Returns:
            (N, 512) float32 numpy array of text embeddings.
        """
        import open_clip
        import torch

        if self._model is None:
            self._load_model()

        tokenizer = open_clip.get_tokenizer(f"hf-hub:{_HF_REPO}")
        tokens = tokenizer(texts).to(self._device)
        with torch.no_grad():
            features = self._model.encode_text(tokens)
        return features.cpu().numpy().astype(np.float32)
