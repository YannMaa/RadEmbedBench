"""Hubness statistics — N_k skewness (Radovanović et al. 2010).

Reference:
    Radovanović et al. 2010 — Hubs in Space: Popular Nearest Neighbors in
    High-Dimensional Data. JMLR.
"""

from __future__ import annotations

import numpy as np

from radembedbench.evals.add_metrics.base import MetricResult


def hubness_stats(Z: np.ndarray, *, k: int = 10) -> MetricResult:
    """Compute N_k occurrence distribution and its skewness (hubness measure).

    For each embedding z, N_k(z) counts how many other embeddings have z in
    their k-nearest-neighbour list. High skewness S_{N_k} > 1.5 indicates
    that a few "hub" embeddings dominate the neighbourhood structure, which
    degrades retrieval quality.

    Args:
        Z: L2-normalized centered embedding matrix (N, D), float32.
            Rows should be unit-norm for cosine-equivalent distances.
        k: Neighbourhood size.

    Returns:
        MetricResult with name='hubness_skewness', value=skewness S_{N_k}.
        Extras: 'k_occurrence_mean', 'k_occurrence_std', 'hub_count' (N_k > 2k).

    References:
        Radovanović et al. 2010, JMLR.
    """
    from scipy.stats import skew

    Z = np.asarray(Z, dtype=np.float32)
    n = Z.shape[0]
    k = min(k, n - 1)

    # Compute cosine similarity matrix via dot product (assumes unit-norm rows).
    # For large N, use batched computation to avoid N×N memory.
    k_occurrence = np.zeros(n, dtype=np.int64)

    batch_size = min(512, n)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = Z[start:end]  # (batch, D)
        # Cosine similarity between batch and all embeddings.
        sims = batch @ Z.T  # (batch, N)
        # Exclude self-similarity by setting diagonal to -inf.
        for i, global_i in enumerate(range(start, end)):
            sims[i, global_i] = -np.inf
        # Find k nearest neighbours (top-k indices by similarity).
        top_k_indices = np.argpartition(sims, -k, axis=1)[:, -k:]
        # Increment occurrence count for each neighbour.
        for indices in top_k_indices:
            k_occurrence[indices] += 1

    s_nk = float(skew(k_occurrence))
    hub_count = int(np.sum(k_occurrence > 2 * k))

    return MetricResult(
        name="hubness_skewness",
        value=s_nk,
        extras={
            "k_occurrence_mean": float(k_occurrence.mean()),
            "k_occurrence_std": float(k_occurrence.std()),
            "hub_count": hub_count,
            "k": k,
        },
    )
