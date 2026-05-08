"""Foundation-model wrappers (frozen embedders).

Phase 0 ships the ``BaseEmbedder`` interface and a ``DummyEmbedder`` for
smoke-testing the pipeline. Concrete wrappers (MedImageInsight, RAD-DINO,
NV-Reason-CXR-3B, BiomedCLIP, DINOv2, CLIP, OpenCLIP) are added in Phase 2.
"""

from radembedbench.models.base import BaseEmbedder, EmbedderInfo
from radembedbench.models.dummy import DummyEmbedder

__all__ = ["BaseEmbedder", "DummyEmbedder", "EmbedderInfo"]
