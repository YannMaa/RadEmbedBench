"""Retrieval evaluators: image-image and image-text Recall@k / nDCG / IRS.

Phase 2 adds dense / FAISS / pathology-conditioned variants.
"""

from radembedbench.evals.retrieval.base import BaseRetrievalEvaluator, RetrievalResult

__all__ = ["BaseRetrievalEvaluator", "RetrievalResult"]
