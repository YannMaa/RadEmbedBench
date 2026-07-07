"""Unit tests for radembedbench.evals.add_metrics.linear_separability_tian.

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


class TestLinearSeparability:
    def test_separable_classes_high_auc(self) -> None:
        """Linearly separable classes must yield macro AUC > 0.9."""
        from radembedbench.evals.add_metrics.linear_separability_tian import linear_separability

        Z, y = _multiclass_matrix(n_classes=4, n_per_class=150, gap=15.0)
        result = linear_separability(Z, y)
        assert result.value > 0.9

    def test_random_labels_low_auc(self) -> None:
        """Random label assignment on a Gaussian matrix must yield AUC close to 0.5."""
        from radembedbench.evals.add_metrics.linear_separability_tian import linear_separability

        rng = np.random.default_rng(20)
        Z = rng.standard_normal((400, 32)).astype(np.float32)
        y = rng.integers(0, 4, size=400)
        result = linear_separability(Z, y)
        assert result.value < 0.75

    def test_returns_metric_result(self) -> None:
        from radembedbench.evals.add_metrics.base import MetricResult
        from radembedbench.evals.add_metrics.linear_separability_tian import linear_separability

        Z, y = _multiclass_matrix()
        result = linear_separability(Z, y)
        assert isinstance(result, MetricResult)
        assert result.name == "linear_separability_auc"
