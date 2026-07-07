"""Unit tests for radembedbench.evals.add_metrics.isotropy_mu_viswanath.

Synthetic numpy matrices with known mathematical properties so expected
outputs can be derived analytically. No real data or model weights.
"""

from __future__ import annotations

import numpy as np


def _isotropic_matrix(n: int = 2000, d: int = 64, seed: int = 0) -> np.ndarray:
    """Random Gaussian matrix — theoretically maximum effective rank."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype(np.float32)


def _rank1_matrix(n: int = 200, d: int = 64) -> np.ndarray:
    """All rows identical → effective rank = 1."""
    row = np.ones(d, dtype=np.float32)
    row /= np.linalg.norm(row)
    return np.tile(row, (n, 1))


class TestIsotropyMu:
    def test_range(self) -> None:
        """Mu & Viswanath isotropy is a proportion in [0, 1]."""
        from radembedbench.evals.add_metrics.isotropy_mu_viswanath import isotropy_mu

        # isotropy_mu requires L2-normalized input (unit-sphere embeddings).
        Z = _isotropic_matrix()
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        result = isotropy_mu(Z)
        assert 0.0 <= result.value <= 1.0

    def test_isotropic_higher_than_rank1(self) -> None:
        """A random isotropic Gaussian (L2-normalized) should score higher than rank-1."""
        from radembedbench.evals.add_metrics.isotropy_mu_viswanath import isotropy_mu

        # Both inputs must be L2-normalized since the metric operates on the unit sphere.
        Z_iso = _isotropic_matrix(n=1000)
        Z_iso /= np.linalg.norm(Z_iso, axis=1, keepdims=True)

        Z_r1 = _rank1_matrix(n=1000)  # Already unit-norm (single direction).

        iso = isotropy_mu(Z_iso).value
        aniso = isotropy_mu(Z_r1).value
        assert iso > aniso

    def test_returns_metric_result(self) -> None:
        from radembedbench.evals.add_metrics.base import MetricResult
        from radembedbench.evals.add_metrics.isotropy_mu_viswanath import isotropy_mu

        Z = _isotropic_matrix()
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        result = isotropy_mu(Z)
        assert isinstance(result, MetricResult)
        assert result.name == "isotropy_mu"
