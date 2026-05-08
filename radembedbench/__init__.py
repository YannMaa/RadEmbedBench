"""RadEmbedBench: representation-centric evaluation framework for radiology foundation models.

Top-level package. Subpackages are organized to mirror the thesis deliverable
structure so Phase 2/3 modules plug in without restructuring:

- ``data``       — dataset registry, splits, manifests
- ``models``     — foundation-model wrappers (frozen embedders)
- ``embeddings`` — extraction pipeline
- ``evals``      — intrinsic / extrinsic / retrieval metrics
- ``reporting``  — retrieval-augmented reporting proxy (Phase 3 Option B)
- ``stats``      — bootstrap, paired tests, MTEB-style aggregation
- ``utils``      — seeds, W&B tracking, hardware fingerprint, logging
"""

from __future__ import annotations

__version__ = "0.0.1"

__all__ = ["__version__"]
