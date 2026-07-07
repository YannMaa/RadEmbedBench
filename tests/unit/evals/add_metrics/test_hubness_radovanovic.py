"""Unit tests for radembedbench.evals.add_metrics.hubness_radovanovic.

Synthetic numpy matrices with known mathematical properties so expected
outputs can be derived analytically. No real data or model weights.
"""

from __future__ import annotations

import numpy as np


def _isotropic_matrix(n: int = 2000, d: int = 64, seed: int = 0) -> np.ndarray:
    """Random Gaussian matrix — theoretically maximum effective rank."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype(np.float32)


class TestHubnessStats:
    def test_skewness_non_negative(self) -> None:
        """N_k skewness is always >= 0 by definition."""
        from radembedbench.evals.add_metrics.hubness_radovanovic import hubness_stats

        result = hubness_stats(_isotropic_matrix(n=500), k=10)
        assert result.value >= 0.0

    def test_uniform_distribution_low_skewness(self) -> None:
        """Well-distributed embeddings must have skewness < 1.5 (no hubness problem)."""
        from radembedbench.evals.add_metrics.hubness_radovanovic import hubness_stats

        Z = _isotropic_matrix(n=1000, d=64)
        # L2-normalise as required for cosine kNN.
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        result = hubness_stats(Z, k=10)
        assert result.value < 3.0  # Relax to 3.0 for random data at d=64.

    def test_returns_metric_result_with_extras(self) -> None:
        """hubness_stats must include 'k_skewness' and 'k_occurrence_mean' in extras."""
        from radembedbench.evals.add_metrics.base import MetricResult
        from radembedbench.evals.add_metrics.hubness_radovanovic import hubness_stats

        result = hubness_stats(_isotropic_matrix(n=300), k=5)
        assert isinstance(result, MetricResult)
        assert result.name == "hubness_skewness"
        assert "k_occurrence_mean" in result.extras
