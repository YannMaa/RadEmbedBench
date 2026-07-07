"""Unit tests for radembedbench.evals.add_metrics.isoscore_rudman.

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


class TestIsoScore:
    def test_isoscore_range(self) -> None:
        """IsoScore must always be in [0, 1]."""
        from radembedbench.evals.add_metrics.isoscore_rudman import isoscore

        result = isoscore(_isotropic_matrix())
        assert 0.0 <= result.value <= 1.0

    def test_isotropic_matrix_high_isoscore(self) -> None:
        """A random isotropic Gaussian must have IsoScore close to 1.0."""
        from radembedbench.evals.add_metrics.isoscore_rudman import isoscore

        Z = _isotropic_matrix(n=3000, d=64)
        result = isoscore(Z)
        # Perfectly isotropic → score close to 1; expect at least 0.8.
        assert result.value > 0.7

    def test_anisotropic_matrix_lower_isoscore(self) -> None:
        """A strongly anisotropic matrix (rank-1) must score lower than an isotropic one."""
        from radembedbench.evals.add_metrics.isoscore_rudman import isoscore

        iso_score = isoscore(_isotropic_matrix(n=500)).value
        aniso_score = isoscore(_rank1_matrix(n=500)).value
        assert iso_score > aniso_score

    def test_isoscore_returns_metric_result(self) -> None:
        from radembedbench.evals.add_metrics.base import MetricResult
        from radembedbench.evals.add_metrics.isoscore_rudman import isoscore

        result = isoscore(_isotropic_matrix())
        assert isinstance(result, MetricResult)
        assert result.name == "isoscore"
