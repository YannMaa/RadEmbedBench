"""Retrieval evaluators for the CBMIR benchmark (Denner et al. 2025).

    faiss_cosine_index          — exact cosine similarity search (FAISS IndexFlatIP)
    precision_at_k_denner       — micro/macro Precision@k
    index_size_ablation_denner  — Precision@k as a function of gallery size

Phase 2 may add dense / pathology-conditioned Recall@k / nDCG variants under
the shared ``BaseRetrievalEvaluator`` scaffold below.
"""

from radembedbench.evals.retrieval.base import BaseRetrievalEvaluator, RetrievalResult
from radembedbench.evals.retrieval.faiss_cosine_index import CosineIndex
from radembedbench.evals.retrieval.index_size_ablation_denner import index_size_ablation
from radembedbench.evals.retrieval.precision_at_k_denner import precision_at_k

__all__ = [
    "BaseRetrievalEvaluator",
    "CosineIndex",
    "RetrievalResult",
    "index_size_ablation",
    "precision_at_k",
]
