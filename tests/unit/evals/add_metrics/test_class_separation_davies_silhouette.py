"""Unit tests for radembedbench.evals.add_metrics.class_separation_davies_silhouette.

Synthetic numpy matrices with known mathematical properties so expected
outputs can be derived analytically. No real data or model weights.
"""

from __future__ import annotations

import numpy as np


def _multiclass_matrix(
    n_classes: int = 4,
    n_per_class: int = 200,
    d: int = 64,
    gap: float = 15.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Multiple well-separated Gaussian clusters. Returns (embeddings, labels)."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_classes, d)).astype(np.float32)
    centres *= gap
    Z, y = [], []
    for cls_id, c in enumerate(centres):
        noise = rng.standard_normal((n_per_class, d)).astype(np.float32) * 0.3
        Z.append(c + noise)
        y.extend([cls_id] * n_per_class)
    return np.vstack(Z).astype(np.float32), np.array(y, dtype=np.int64)


class TestClassSeparation:
    def test_separated_clusters_low_db(self) -> None:
        """Well-separated clusters must have Davies-Bouldin index close to 0."""
        from radembedbench.evals.add_metrics.class_separation_davies_silhouette import (
            class_separation,
        )

        Z, y = _multiclass_matrix(n_classes=3, n_per_class=100, gap=20.0)
        result = class_separation(Z, y)
        # DB index: lower = better separation.
        assert result.extras["davies_bouldin"] < 1.0

    def test_separated_clusters_high_silhouette(self) -> None:
        """Well-separated clusters must have silhouette score close to 1."""
        from radembedbench.evals.add_metrics.class_separation_davies_silhouette import (
            class_separation,
        )

        Z, y = _multiclass_matrix(n_classes=3, n_per_class=100, gap=20.0)
        result = class_separation(Z, y)
        assert result.extras["silhouette"] > 0.8

    def test_returns_metric_result(self) -> None:
        from radembedbench.evals.add_metrics.base import MetricResult
        from radembedbench.evals.add_metrics.class_separation_davies_silhouette import (
            class_separation,
        )

        Z, y = _multiclass_matrix()
        result = class_separation(Z, y)
        assert isinstance(result, MetricResult)
