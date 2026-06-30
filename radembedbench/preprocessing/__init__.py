"""Canonical preprocessing utilities for embedding vectors.

Two distinct pipelines are provided, matching the protocol in RESEARCH_BRIEF.md:

- GEOMETRY: center (+ optional ABTT) — for hubness, RankMe, IsoScore, linear probe.
- RETRIEVAL: L2-normalize only — for FAISS cosine index (Denner et al. protocol).

Import surface::

    from radembedbench.preprocessing import Pipeline, center, l2_normalize, preprocess
"""

from radembedbench.preprocessing.transforms import Pipeline, center, l2_normalize, preprocess

__all__ = ["Pipeline", "center", "l2_normalize", "preprocess"]
