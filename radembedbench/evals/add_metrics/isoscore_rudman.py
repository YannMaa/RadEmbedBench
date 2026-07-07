"""IsoScore — isotropy via covariance spectrum (Rudman et al. 2022).

Reference:
    Rudman et al. 2022 — IsoScore: Measuring the uniformity of embedding
    space utilization. https://arxiv.org/abs/2210.02885
"""

from __future__ import annotations

import numpy as np

from radembedbench.evals.add_metrics.base import MetricResult


def isoscore(Z: np.ndarray) -> MetricResult:
    """Compute IsoScore: how uniformly the covariance spectrum is distributed.

    IsoScore measures how close the embedding covariance matrix is to a
    scaled identity (isotropic). Score of 1.0 = perfectly isotropic;
    0.0 = rank-1 (all variance on one axis).

    Args:
        Z: Centered embedding matrix (N, D), float32.

    Returns:
        MetricResult with name='isoscore', value ∈ [0, 1].

    References:
        Rudman et al. 2022 (https://arxiv.org/abs/2210.02885)
    """
    Z = np.asarray(Z, dtype=np.float32)
    n, d = Z.shape

    # Compute empirical covariance matrix (D×D).
    cov = (Z.T @ Z) / (n - 1)

    # Eigenvalues of the covariance matrix (all non-negative for PSD matrix).
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.maximum(eigenvalues, 0.0)  # Clip numerical negatives.

    ev_sum = eigenvalues.sum()
    if ev_sum < 1e-12:
        return MetricResult(name="isoscore", value=0.0)

    # Normalize to a probability distribution over d eigenvalues.
    p = eigenvalues / ev_sum
    p = np.clip(p, 1e-10, None)

    # IsoScore = exp(entropy(p)) / d — normalized by maximum possible entropy.
    # Maximum entropy = log(d) when all eigenvalues are equal.
    entropy = -np.sum(p * np.log(p))
    score = float(np.exp(entropy) / d)

    return MetricResult(name="isoscore", value=min(score, 1.0))
