"""Embedding extraction pipeline.

Stable interface in Phase 0. Phase 2 fills in:

- batched extraction with mixed-precision
- pooling-strategy ablations (CLS / mean / attention)
- L2-normalised + raw float32 + float16 storage
- sanity checks (identity, light augmentation)
"""

from radembedbench.embeddings.base import EmbeddingArtifact, EmbeddingExtractor

__all__ = ["EmbeddingArtifact", "EmbeddingExtractor"]
