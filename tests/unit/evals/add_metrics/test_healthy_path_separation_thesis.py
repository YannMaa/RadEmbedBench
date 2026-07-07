"""Unit tests for radembedbench.evals.add_metrics.healthy_path_separation_thesis.

Synthetic numpy matrices with known mathematical properties so expected
outputs can be derived analytically. No real data or model weights.
"""

from __future__ import annotations

import numpy as np


def _two_cluster_matrix(
    n_per_cluster: int = 500,
    d: int = 64,
    gap: float = 20.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Two well-separated Gaussian clusters. Returns (embeddings, binary_labels).

    Clusters are built to remain tight after L2 normalization by placing each
    cluster far from the origin along orthogonal axes with small noise (std=0.05).
    This ensures the two clusters map to opposite poles on the unit sphere.
    """
    rng = np.random.default_rng(seed)
    # Cluster 1: points near +gap along first axis.
    c1 = rng.standard_normal((n_per_cluster, d)).astype(np.float32) * 0.05
    c1[:, 0] += gap
    # Cluster 2: points near -gap along first axis (opposite pole on unit sphere).
    c2 = rng.standard_normal((n_per_cluster, d)).astype(np.float32) * 0.05
    c2[:, 0] -= gap
    Z = np.vstack([c1, c2])
    y = np.array([0] * n_per_cluster + [1] * n_per_cluster, dtype=np.int64)
    return Z, y


class TestHealthyPathSeparation:
    def test_positive_margin_when_separated(self) -> None:
        """When healthy and pathological clusters are well-separated, margin must be > 0."""
        from radembedbench.evals.add_metrics.healthy_path_separation_thesis import (
            healthy_path_separation,
        )

        Z, y_binary = _two_cluster_matrix(gap=20.0)
        # L2-normalise for cosine-based separation.
        Z_n = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        result = healthy_path_separation(Z_n, y_binary)
        assert result.value > 0.0

    def test_margin_key_in_extras(self) -> None:
        from radembedbench.evals.add_metrics.healthy_path_separation_thesis import (
            healthy_path_separation,
        )

        Z, y_binary = _two_cluster_matrix(gap=15.0)
        Z_n = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        result = healthy_path_separation(Z_n, y_binary)
        assert "separation_margin" in result.extras
        assert "inter_centroid_cosine" in result.extras

    def test_returns_metric_result(self) -> None:
        from radembedbench.evals.add_metrics.base import MetricResult
        from radembedbench.evals.add_metrics.healthy_path_separation_thesis import (
            healthy_path_separation,
        )

        Z, y_binary = _two_cluster_matrix()
        Z_n = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        result = healthy_path_separation(Z_n, y_binary)
        assert isinstance(result, MetricResult)
        assert result.name == "healthy_path_separation"
