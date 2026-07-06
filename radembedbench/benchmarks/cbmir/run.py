"""CBMIR benchmark orchestrator (Denner et al. 2025 protocol).

Thin, Hydra-free glue: takes pre-extracted, already-preprocessed gallery/query
embedding + label arrays in, calls into ``radembedbench.evals.retrieval`` and
``radembedbench.evals.extrinsic`` for the actual metric math, and returns a
plain JSON-serialisable results dict. No ``DictConfig`` is required — CLI
parameter resolution (paths, Hydra overrides) lives in ``scripts/run_cbmir.py``.

Pipeline:
    1. (caller) Apply RETRIEVAL preprocessing (L2 normalize only) — see
       ``radembedbench.preprocessing``.
    2. Build a FAISS IndexFlatIP over the gallery.
    3. Evaluate P@k (micro + macro) for each ``k`` in ``k_values``.
    4. Run kNN classification and a single-split linear probe.
    5. Run the index-size ablation.
"""

from __future__ import annotations

import logging

import numpy as np

from radembedbench.evals.extrinsic.knn_probe_denner import knn_classify
from radembedbench.evals.extrinsic.linear_probe_denner import linear_probe_eval
from radembedbench.evals.retrieval.faiss_cosine_index import CosineIndex
from radembedbench.evals.retrieval.index_size_ablation_denner import index_size_ablation
from radembedbench.evals.retrieval.precision_at_k_denner import precision_at_k

log = logging.getLogger(__name__)

_DEFAULT_K_VALUES = [1, 3, 5, 10]
_DEFAULT_ABLATION_SIZES = [5, 10, 20, 50, 100, 200, 500, 1000, 3000]


def run_cbmir_pipeline(
    gallery_embeddings: np.ndarray,
    gallery_labels: np.ndarray,
    query_embeddings: np.ndarray,
    query_labels: np.ndarray,
    *,
    k_values: list[int] | None = None,
    knn_k: int = 5,
    ablation_sizes: list[int] | None = None,
) -> dict:
    """Run the full CBMIR evaluation and return a results dict.

    Args:
        gallery_embeddings: (N_gallery, D) float32. Should already be
            L2-normalized (RETRIEVAL preprocessing) by the caller.
        gallery_labels: (N_gallery,) integer single-label class indices.
        query_embeddings: (N_query, D) float32, L2-normalized.
        query_labels: (N_query,) integer single-label class indices.
        k_values: Precision@k values to evaluate. Defaults to [1, 3, 5, 10].
        knn_k: Number of neighbours for the kNN probe.
        ablation_sizes: Gallery sizes (per class) for the index-size ablation.

    Returns:
        Dict with keys: 'n_gallery', 'n_query', 'embedding_dim',
        'precision_at_k' (dict keyed by 'p_at_{k}'), 'knn', 'linear_probe',
        'ablation' (dict keyed by size, as str).
    """
    gallery_embeddings = np.asarray(gallery_embeddings, dtype=np.float32)
    query_embeddings = np.asarray(query_embeddings, dtype=np.float32)
    gallery_labels = np.asarray(gallery_labels, dtype=np.int64)
    query_labels = np.asarray(query_labels, dtype=np.int64)

    k_values = list(k_values) if k_values is not None else list(_DEFAULT_K_VALUES)
    ablation_sizes = (
        list(ablation_sizes) if ablation_sizes is not None else list(_DEFAULT_ABLATION_SIZES)
    )

    log.info(
        "CBMIR: gallery=%d, query=%d, dim=%d",
        len(gallery_embeddings), len(query_embeddings), gallery_embeddings.shape[1],
    )

    results: dict = {
        "n_gallery": len(gallery_embeddings),
        "n_query": len(query_embeddings),
        "embedding_dim": int(gallery_embeddings.shape[1]),
    }

    # --- P@k evaluation ---
    k_max = max(k_values)
    log.info("Building FAISS index and retrieving top-%d", k_max)
    index = CosineIndex.from_embeddings(gallery_embeddings)
    _, top_indices = index.query(query_embeddings, k=k_max)
    retrieved_labels = gallery_labels[top_indices]

    results["precision_at_k"] = {}
    for k in k_values:
        p_at_k = precision_at_k(retrieved_labels, query_labels, k=k)
        results["precision_at_k"][f"p_at_{k}"] = p_at_k
        log.info("P@%d — micro=%.4f, macro=%.4f", k, p_at_k["micro"], p_at_k["macro"])

    # --- kNN classification ---
    log.info("Running kNN classification (k=%d)", knn_k)
    knn_result = knn_classify(
        gallery_embeddings, gallery_labels, query_embeddings, query_labels, k=knn_k
    )
    results["knn"] = knn_result
    log.info("kNN — F1=%.4f, AURPC=%.4f", knn_result["f1_macro"], knn_result["aurpc"])

    # --- Linear probe ---
    log.info("Running linear probe evaluation")
    probe_result = linear_probe_eval(
        gallery_embeddings, gallery_labels, query_embeddings, query_labels
    )
    results["linear_probe"] = probe_result
    log.info(
        "Linear probe — F1=%.4f, AURPC=%.4f",
        probe_result["f1_macro"], probe_result["aurpc"],
    )

    # --- Index-size ablation ---
    log.info("Running index-size ablation (sizes=%s)", ablation_sizes)
    ablation = index_size_ablation(
        gallery_embeddings, gallery_labels, query_embeddings, query_labels, sizes=ablation_sizes
    )
    results["ablation"] = {str(size): metrics for size, metrics in ablation.items()}

    return results
