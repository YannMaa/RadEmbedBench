"""Unit tests for radembedbench.evals.extrinsic.mean_average_precision_wang.

Synthetic in-memory data — no real images, no disk I/O.
"""

from __future__ import annotations

import numpy as np
import pytest


class TestMeanAveragePrecision:
    def test_perfect_ranking_gives_map_one(self) -> None:
        """Perfect score ordering for each positive class must yield mAP == 1.0."""
        from radembedbench.evals.extrinsic.mean_average_precision_wang import (
            mean_average_precision,
        )

        n, n_classes = 20, 3
        y_true = np.zeros((n, n_classes), dtype=np.float32)
        y_score = np.zeros((n, n_classes), dtype=np.float32)
        # Each sample is positive for exactly one class.
        for i in range(n):
            cls = i % n_classes
            y_true[i, cls] = 1.0
            y_score[i, cls] = 1.0  # Perfect confidence.
        result = mean_average_precision(y_true, y_score)
        assert result["map"] == pytest.approx(1.0, abs=1e-5)

    def test_random_scores_give_low_map(self) -> None:
        """Random score ordering should produce mAP close to class prevalence (random baseline)."""
        from radembedbench.evals.extrinsic.mean_average_precision_wang import (
            mean_average_precision,
        )

        rng = np.random.default_rng(10)
        n, n_classes = 200, 5
        y_true = (rng.random((n, n_classes)) > 0.8).astype(np.float32)
        y_score = rng.random((n, n_classes)).astype(np.float32)
        result = mean_average_precision(y_true, y_score)
        # mAP for random scores ≈ prevalence (~0.2); should be well below 0.5.
        assert result["map"] < 0.5

    def test_map_returns_dict_with_required_keys(self) -> None:
        from radembedbench.evals.extrinsic.mean_average_precision_wang import (
            mean_average_precision,
        )

        y_true = np.eye(4, dtype=np.float32)
        y_score = np.eye(4, dtype=np.float32)
        result = mean_average_precision(y_true, y_score)
        assert "map" in result
