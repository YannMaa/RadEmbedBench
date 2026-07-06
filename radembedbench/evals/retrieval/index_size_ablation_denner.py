"""Index-size ablation for CBMIR retrieval (Denner et al. 2025, Section 4.3).

Varies the gallery size and records Precision@k for each configuration,
using the exact FAISS cosine index from ``faiss_cosine_index``.
"""

from __future__ import annotations

import numpy as np

from radembedbench.evals.retrieval.faiss_cosine_index import CosineIndex
from radembedbench.evals.retrieval.precision_at_k_denner import precision_at_k


def index_size_ablation(
    gallery_embeddings: np.ndarray,
    gallery_labels: np.ndarray,
    query_embeddings: np.ndarray,
    query_labels: np.ndarray,
    sizes: list[int],
    k: int = 1,
    seed: int = 0,
) -> dict[int, dict[str, float]]:
    """Vary the gallery size and record P@k for each configuration.

    For each size n, subsample at most n images per class from the gallery
    and evaluate P@k against the full query set. This reproduces the
    index-size ablation from Denner et al. 2025 (Section 4.3).

    Args:
        gallery_embeddings: (N_gallery, D) float32, L2-normalized.
        gallery_labels: (N_gallery,) integer labels.
        query_embeddings: (N_query, D) float32, L2-normalized.
        query_labels: (N_query,) integer labels.
        sizes: List of gallery sizes (samples per class) to evaluate.
        k: Top-k for precision computation.
        seed: RNG seed for subsampling.

    Returns:
        Dict mapping each size to its precision_at_k result dict.
    """
    rng = np.random.default_rng(seed)
    results: dict[int, dict[str, float]] = {}
    unique_classes = np.unique(gallery_labels)

    for n_per_class in sizes:
        # Subsample gallery: at most n_per_class images per class.
        keep_indices: list[int] = []
        for cls in unique_classes:
            cls_indices = np.where(gallery_labels == cls)[0]
            chosen = rng.choice(
                cls_indices,
                size=min(n_per_class, len(cls_indices)),
                replace=False,
            )
            keep_indices.extend(chosen.tolist())

        sub_emb = gallery_embeddings[keep_indices]
        sub_labels = gallery_labels[keep_indices]

        # Build FAISS index and retrieve top-k.
        index = CosineIndex.from_embeddings(sub_emb)
        k_eff = min(k, len(sub_emb))
        _, top_indices = index.query(query_embeddings, k=k_eff)
        retrieved_labels = sub_labels[top_indices]

        results[n_per_class] = precision_at_k(retrieved_labels, query_labels, k=k)

    return results
