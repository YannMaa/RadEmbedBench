"""Precision@k for single-label content-based image retrieval (Denner et al. 2025).

Reference: https://github.com/MIC-DKFZ/foundation-models-for-cbmir
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def precision_at_k(
    retrieved_labels: np.ndarray,
    query_labels: np.ndarray,
    k: int,
) -> dict[str, float]:
    """Compute micro and macro Precision@k for single-label retrieval.

    Args:
        retrieved_labels: (N_query, K_max) integer label array. Column j is the
            label of the j-th retrieved gallery item for each query.
            Only the first min(k, K_max) columns are used.
        query_labels: (N_query,) integer ground-truth label for each query.
        k: Number of top retrievals to consider.

    Returns:
        Dict with 'micro' (sample-averaged) and 'macro' (class-averaged) P@k.
    """
    retrieved_labels = np.asarray(retrieved_labels, dtype=np.int64)
    query_labels = np.asarray(query_labels, dtype=np.int64)
    k_eff = min(k, retrieved_labels.shape[1])

    # Compute fraction of the top-k retrieved items that match the query label.
    # P@k = (# correctly retrieved) / k — not a binary hit indicator.
    top_k = retrieved_labels[:, :k_eff]  # (N_query, k_eff)
    matches = (top_k == query_labels[:, None]).astype(np.float32)  # (N_query, k_eff)
    correct = matches.sum(axis=1) / k_eff  # (N_query,) fractional precision

    # Micro: simple mean over all queries.
    micro = float(correct.mean())

    # Macro: mean P@k per unique class.
    class_precisions: dict[int, list[float]] = defaultdict(list)
    for i, cls in enumerate(query_labels):
        class_precisions[int(cls)].append(float(correct[i]))

    macro = float(np.mean([np.mean(vals) for vals in class_precisions.values()]))

    return {"micro": micro, "macro": macro}
