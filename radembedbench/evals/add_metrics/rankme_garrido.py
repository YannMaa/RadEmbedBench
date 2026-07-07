"""RankMe — effective rank (Garrido et al. 2023).

Reference:
    Garrido et al. 2023 — RankMe: Assessing the downstream performance of
    pretrained self-supervised representations by their rank.
    https://arxiv.org/abs/2210.01871
"""

from __future__ import annotations

import warnings

import numpy as np

from radembedbench.evals.add_metrics.base import MetricResult

# Minimum sample count required for reliable RankMe estimation (Garrido et al. 2023).
_RANKME_MIN_N = 25_600


def rankme(Z: np.ndarray) -> MetricResult:
    """Compute the effective rank of the embedding matrix.

    Effective rank is defined as exp(H(p)) where H is the entropy of the
    singular-value probability distribution p_i = sigma_i / sum(sigma).
    A higher value indicates that the embedding space uses more dimensions
    evenly (better representational capacity).

    Args:
        Z: Centered embedding matrix (N, D), float32. Must be centered before
           calling (apply preprocessing.center() first).

    Returns:
        MetricResult with name='rankme', value=effective_rank. Extras contain
        'n_samples' and a 'low_n_warning' flag if N < 25,600.

    References:
        Garrido et al. 2023 (https://arxiv.org/abs/2210.01871)
    """
    Z = np.asarray(Z, dtype=np.float32)
    n_samples = Z.shape[0]

    low_n_warning = n_samples < _RANKME_MIN_N
    if low_n_warning:
        warnings.warn(
            f"RankMe computed on N={n_samples} samples (recommended ≥ {_RANKME_MIN_N}). "
            "Effective rank estimate may be unreliable.",
            UserWarning,
            stacklevel=2,
        )

    # Singular values via thin SVD (memory-efficient for large N).
    singular_values = np.linalg.svd(Z, compute_uv=False)
    # Normalize to a probability distribution.
    sv_sum = singular_values.sum()
    if sv_sum < 1e-12:
        return MetricResult(name="rankme", value=1.0, extras={"n_samples": n_samples})

    p = singular_values / sv_sum
    # Clamp near-zero probabilities to avoid log(0).
    p = np.clip(p, 1e-10, None)
    entropy = -np.sum(p * np.log(p))
    effective_rank = float(np.exp(entropy))

    return MetricResult(
        name="rankme",
        value=effective_rank,
        extras={"n_samples": n_samples, "low_n_warning": low_n_warning},
    )
