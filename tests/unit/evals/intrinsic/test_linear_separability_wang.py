"""Unit tests for radembedbench.evals.intrinsic.linear_separability_wang.

Synthetic in-memory data — no real images, no disk I/O.
"""

from __future__ import annotations

import numpy as np


def _make_disjoint_multilabel_split(
    n_classes: int,
    n_patients_per_class: int,
    dim: int,
    seed: int,
    centres: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    embeddings, labels, patient_ids = [], [], []
    counter = 0
    for cls_id, centre in enumerate(centres):
        for _ in range(n_patients_per_class):
            pid = f"p_{seed}_{counter:04d}"
            counter += 1
            noise = rng.standard_normal(dim).astype(np.float32) * 0.1
            embeddings.append(centre + noise)
            row = np.zeros(n_classes, dtype=np.float32)
            row[cls_id] = 1.0
            labels.append(row)
            patient_ids.append(pid)
    return (
        np.vstack(embeddings).astype(np.float32),
        np.stack(labels).astype(np.float32),
        patient_ids,
    )


def _make_disjoint_multiclass_split(
    n_classes: int,
    n_patients_per_class: int,
    dim: int,
    seed: int,
    centres: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    emb, _, pids = _make_disjoint_multilabel_split(
        n_classes, n_patients_per_class, dim, seed, centres
    )
    y = np.repeat(np.arange(n_classes), n_patients_per_class).astype(np.int64)
    return emb, y, pids


def _well_separated_centres(n_classes: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_classes, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    return centres * 10.0


class TestRunLinearProbeShotCurve:
    def test_multilabel_separable_high_map(self) -> None:
        from radembedbench.evals.intrinsic.linear_separability_wang import (
            run_linear_probe_shot_curve,
        )

        n_classes, dim = 3, 16
        centres = _well_separated_centres(n_classes, dim, seed=0)
        train_emb, train_labels, train_pids = _make_disjoint_multilabel_split(
            n_classes, n_patients_per_class=8, dim=dim, seed=1, centres=centres
        )
        test_emb, test_labels, _ = _make_disjoint_multilabel_split(
            n_classes, n_patients_per_class=4, dim=dim, seed=2, centres=centres
        )

        results = run_linear_probe_shot_curve(
            train_emb,
            train_labels,
            train_pids,
            test_emb,
            test_labels,
            task_type="multilabel",
            shot_counts=[2],
            n_repeats=3,
            seed=0,
        )
        entry = results["2"]
        assert entry["map_mean"] > 0.5
        assert entry["auc_mean"] > 0.5
        assert entry["n_support_images_mean"] > 0
        assert entry["compute_seconds_mean"] >= 0.0

    def test_multiclass_separable_high_accuracy(self) -> None:
        from radembedbench.evals.intrinsic.linear_separability_wang import (
            run_linear_probe_shot_curve,
        )

        n_classes, dim = 3, 16
        centres = _well_separated_centres(n_classes, dim, seed=3)
        train_emb, train_labels, train_pids = _make_disjoint_multiclass_split(
            n_classes, n_patients_per_class=8, dim=dim, seed=4, centres=centres
        )
        test_emb, test_labels, _ = _make_disjoint_multiclass_split(
            n_classes, n_patients_per_class=4, dim=dim, seed=5, centres=centres
        )

        results = run_linear_probe_shot_curve(
            train_emb,
            train_labels,
            train_pids,
            test_emb,
            test_labels,
            task_type="multiclass",
            shot_counts=[2],
            n_repeats=3,
            seed=0,
        )
        entry = results["2"]
        assert entry["accuracy_mean"] > 0.5
        assert entry["auc_mean"] > 0.5

    def test_random_multilabel_labels_near_chance(self) -> None:
        from radembedbench.evals.intrinsic.linear_separability_wang import (
            run_linear_probe_shot_curve,
        )

        rng = np.random.default_rng(10)
        n_train, n_test, n_classes, dim = 60, 40, 4, 16
        train_emb = rng.standard_normal((n_train, dim)).astype(np.float32)
        test_emb = rng.standard_normal((n_test, dim)).astype(np.float32)
        train_labels = (rng.random((n_train, n_classes)) > 0.5).astype(np.float32)
        test_labels = (rng.random((n_test, n_classes)) > 0.5).astype(np.float32)
        train_pids = [f"p_{i // 3}" for i in range(n_train)]

        results = run_linear_probe_shot_curve(
            train_emb,
            train_labels,
            train_pids,
            test_emb,
            test_labels,
            task_type="multilabel",
            shot_counts=[2],
            n_repeats=2,
            seed=0,
        )
        assert results["2"]["map_mean"] < 0.85

    def test_support_images_scale_with_shot_count(self) -> None:
        from radembedbench.evals.intrinsic.linear_separability_wang import (
            run_linear_probe_shot_curve,
        )

        n_classes, dim = 4, 12
        centres = _well_separated_centres(n_classes, dim, seed=11)
        train_emb, train_labels, train_pids = _make_disjoint_multilabel_split(
            n_classes, n_patients_per_class=10, dim=dim, seed=12, centres=centres
        )
        test_emb, test_labels, _ = _make_disjoint_multilabel_split(
            n_classes, n_patients_per_class=4, dim=dim, seed=13, centres=centres
        )

        results = run_linear_probe_shot_curve(
            train_emb,
            train_labels,
            train_pids,
            test_emb,
            test_labels,
            task_type="multilabel",
            shot_counts=[1, 3],
            n_repeats=2,
            seed=0,
        )
        assert results["3"]["n_support_images_mean"] >= results["1"]["n_support_images_mean"]


class TestRunLinearProbeFullPool:
    def test_multilabel_full_pool(self) -> None:
        from radembedbench.evals.intrinsic.linear_separability_wang import (
            run_linear_probe_full_pool,
        )

        n_classes, dim = 3, 16
        centres = _well_separated_centres(n_classes, dim, seed=20)
        train_emb, train_labels, _ = _make_disjoint_multilabel_split(
            n_classes, n_patients_per_class=10, dim=dim, seed=21, centres=centres
        )
        test_emb, test_labels, _ = _make_disjoint_multilabel_split(
            n_classes, n_patients_per_class=5, dim=dim, seed=22, centres=centres
        )

        out = run_linear_probe_full_pool(
            train_emb, train_labels, test_emb, test_labels, task_type="multilabel", seed=0
        )
        assert out["map"] > 0.5
        assert out["auc_macro"] > 0.5
        assert out["n_support_images"] == len(train_emb)
        assert out["compute_seconds"] >= 0.0

    def test_multiclass_full_pool(self) -> None:
        from radembedbench.evals.intrinsic.linear_separability_wang import (
            run_linear_probe_full_pool,
        )

        n_classes, dim = 3, 16
        centres = _well_separated_centres(n_classes, dim, seed=30)
        train_emb, train_labels, _ = _make_disjoint_multiclass_split(
            n_classes, n_patients_per_class=10, dim=dim, seed=31, centres=centres
        )
        test_emb, test_labels, _ = _make_disjoint_multiclass_split(
            n_classes, n_patients_per_class=5, dim=dim, seed=32, centres=centres
        )

        out = run_linear_probe_full_pool(
            train_emb, train_labels, test_emb, test_labels, task_type="multiclass", seed=0
        )
        assert out["accuracy"] > 0.5
        assert out["auc_macro"] > 0.5
        assert out["n_support_images"] == len(train_emb)
