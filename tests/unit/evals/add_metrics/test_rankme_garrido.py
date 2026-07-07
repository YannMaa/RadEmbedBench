"""Unit tests for radembedbench.evals.add_metrics.rankme_garrido.

Synthetic numpy matrices with known mathematical properties so expected
outputs can be derived analytically. No real data or model weights.
"""

from __future__ import annotations

import numpy as np
import pytest


def _isotropic_matrix(n: int = 2000, d: int = 64, seed: int = 0) -> np.ndarray:
    """Random Gaussian matrix — theoretically maximum effective rank."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype(np.float32)


def _rank1_matrix(n: int = 200, d: int = 64) -> np.ndarray:
    """All rows identical → effective rank = 1."""
    row = np.ones(d, dtype=np.float32)
    row /= np.linalg.norm(row)
    return np.tile(row, (n, 1))


class TestRankMe:
    def test_isotropic_matrix_high_rankme(self) -> None:
        """A random Gaussian matrix has effective rank close to d."""
        from radembedbench.evals.add_metrics.rankme_garrido import rankme

        Z = _isotropic_matrix(n=3000, d=64)
        result = rankme(Z)
        # Effective rank of a full-rank Gaussian should be well above d/2.
        assert result.value > 30.0

    def test_rank1_matrix_rankme_near_one(self) -> None:
        """A rank-1 matrix (all rows identical) must have effective rank near 1."""
        from radembedbench.evals.add_metrics.rankme_garrido import rankme

        Z = _rank1_matrix(n=200, d=64)
        result = rankme(Z)
        assert result.value == pytest.approx(1.0, abs=0.5)

    def test_rankme_returns_metric_result(self) -> None:
        """rankme must return a MetricResult with name='rankme' and a scalar value."""
        from radembedbench.evals.add_metrics.base import MetricResult
        from radembedbench.evals.add_metrics.rankme_garrido import rankme

        result = rankme(_isotropic_matrix())
        assert isinstance(result, MetricResult)
        assert result.name == "rankme"
        assert isinstance(result.value, float)

    def test_rankme_positive(self) -> None:
        """Effective rank must always be positive."""
        from radembedbench.evals.add_metrics.rankme_garrido import rankme

        assert rankme(_isotropic_matrix()).value > 0.0
        assert rankme(_rank1_matrix()).value > 0.0
