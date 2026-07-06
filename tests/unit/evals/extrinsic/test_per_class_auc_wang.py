"""Unit tests for radembedbench.evals.extrinsic.per_class_auc_wang.

Synthetic in-memory data — no real images, no disk I/O.
"""

from __future__ import annotations

import numpy as np
import pytest


class TestPerClassAuc:
    def test_returns_entry_for_every_class(self) -> None:
        """Output dict must contain one AUC value per label column."""
        from radembedbench.evals.extrinsic.per_class_auc_wang import per_class_auc

        n_classes = 5
        rng = np.random.default_rng(11)
        y_true = (rng.random((100, n_classes)) > 0.7).astype(np.float32)
        y_score = rng.random((100, n_classes)).astype(np.float32)
        result = per_class_auc(y_true, y_score)
        assert len(result) == n_classes

    def test_perfect_classifier_auc_one(self) -> None:
        """A perfect per-class classifier must achieve AUC == 1.0 for each class."""
        from radembedbench.evals.extrinsic.per_class_auc_wang import per_class_auc

        n, n_classes = 50, 3
        y_true = np.zeros((n, n_classes), dtype=np.float32)
        y_score = np.zeros((n, n_classes), dtype=np.float32)
        for i in range(n):
            cls = i % n_classes
            y_true[i, cls] = 1.0
            y_score[i, cls] = 1.0
        result = per_class_auc(y_true, y_score)
        for auc_val in result.values():
            assert auc_val == pytest.approx(1.0, abs=1e-5)

    def test_auc_values_in_valid_range(self) -> None:
        from radembedbench.evals.extrinsic.per_class_auc_wang import per_class_auc

        rng = np.random.default_rng(12)
        y_true = (rng.random((80, 4)) > 0.6).astype(np.float32)
        y_score = rng.random((80, 4)).astype(np.float32)
        result = per_class_auc(y_true, y_score)
        for auc_val in result.values():
            assert 0.0 <= auc_val <= 1.0
