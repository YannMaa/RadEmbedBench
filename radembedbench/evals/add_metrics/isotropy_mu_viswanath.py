"""isotropy_mu — partition-function isotropy (Mu & Viswanath 2018).

Reference:
    Mu & Viswanath 2018 — All-but-the-Top: Simple and effective
    postprocessing for word representations.
    https://arxiv.org/abs/1702.01417
"""

from __future__ import annotations

import numpy as np

from radembedbench.evals.add_metrics.base import MetricResult


def isotropy_mu(Z: np.ndarray, *, n_directions: int = 512, seed: int = 0) -> MetricResult:
    """Compute the Mu & Viswanath (2018) directional isotropy score.

    Estimates the fraction of random projection directions d for which the
    partition function Z(d) is above the minimum. A higher score indicates
    that more directions carry roughly equal embedding mass (more isotropic).

    Args:
        Z: L2-normalized centered embedding matrix (N, D), float32.
        n_directions: Number of random unit vectors to sample.
        seed: RNG seed for reproducibility.

    Returns:
        MetricResult with name='isotropy_mu', value ∈ [0, 1].

    References:
        Mu & Viswanath 2018 (https://arxiv.org/abs/1702.01417)
    """
    Z = np.asarray(Z, dtype=np.float32)
    _n, d = Z.shape
    rng = np.random.default_rng(seed)

    # Sample random unit vectors.
    directions = rng.standard_normal((n_directions, d)).astype(np.float32)
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions /= np.maximum(norms, 1e-12)

    # Partition function: Z(u) = (1/N) * sum_i exp(u^T z_i).
    # Use log-sum-exp for numerical stability.
    log_partition = np.array(
        [np.log(np.mean(np.exp(np.clip(Z @ d, -30, 30)))) for d in directions],
        dtype=np.float64,
    )

    # Isotropy = min(Z(u)) / max(Z(u)) across sampled directions.
    # Isotropic distribution → all partition functions equal → ratio = 1.0.
    # Rank-1 / anisotropic → one direction dominates → ratio near 0.
    min_lp = log_partition.min()
    max_lp = log_partition.max()
    if max_lp - min_lp < 1e-8:
        return MetricResult(name="isotropy_mu", value=1.0)

    # Transform from log-space: exp(min_lp) / exp(max_lp) = exp(min - max).
    score = float(np.exp(min_lp - max_lp))
    return MetricResult(name="isotropy_mu", value=float(np.clip(score, 0.0, 1.0)))
