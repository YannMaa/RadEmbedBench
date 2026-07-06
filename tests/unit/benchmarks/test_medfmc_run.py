"""Unit tests for radembedbench.benchmarks.medfmc.run.run_medfmc_pipeline.

Tests the orchestrator directly with in-memory numpy arrays (no .npz I/O,
no Hydra) — the full-artifact round trip is covered by the root-level
``tests/test_medfmc_pipeline.py`` integration test.
"""

from __future__ import annotations

import numpy as np


def _make_disjoint_split(centres: np.ndarray, n_patients_per_class: int, seed: int):
    n_classes, _dim = centres.shape
    rng = np.random.default_rng(seed)
    embeddings, labels, patient_ids = [], [], []
    counter = 0
    for cls_id, centre in enumerate(centres):
        for _ in range(n_patients_per_class):
            pid = f"p_{seed}_{counter:04d}"
            counter += 1
            noise = rng.standard_normal(centres.shape[1]).astype(np.float32) * 0.1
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


def test_run_medfmc_pipeline_returns_expected_keys() -> None:
    from radembedbench.benchmarks.medfmc.run import run_medfmc_pipeline

    n_classes, dim = 3, 12
    centre_rng = np.random.default_rng(42)
    centres = centre_rng.standard_normal((n_classes, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    centres *= 10.0

    train_emb, train_labels, train_pids = _make_disjoint_split(centres, n_patients_per_class=6, seed=0)
    test_emb, test_labels, _ = _make_disjoint_split(centres, n_patients_per_class=4, seed=1)

    results = run_medfmc_pipeline(
        train_emb, train_labels, train_pids, test_emb, test_labels,
        shot_counts=[1, 2], n_repeats=3, seed=0,
    )

    assert set(results.keys()) == {"n_train", "n_test", "n_classes", "embedding_dim", "shot_curve"}
    assert results["n_train"] == len(train_emb)
    assert results["n_test"] == len(test_emb)
    assert results["n_classes"] == n_classes
    assert results["embedding_dim"] == dim
    assert set(results["shot_curve"].keys()) == {"1", "2"}


def test_run_medfmc_pipeline_defaults_apply_without_explicit_kwargs() -> None:
    from radembedbench.benchmarks.medfmc.run import run_medfmc_pipeline

    n_classes, dim = 2, 8
    centre_rng = np.random.default_rng(7)
    centres = centre_rng.standard_normal((n_classes, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    centres *= 10.0

    train_emb, train_labels, train_pids = _make_disjoint_split(centres, n_patients_per_class=12, seed=2)
    test_emb, test_labels, _ = _make_disjoint_split(centres, n_patients_per_class=5, seed=3)

    results = run_medfmc_pipeline(train_emb, train_labels, train_pids, test_emb, test_labels)
    assert set(results["shot_curve"].keys()) == {"1", "5", "10"}
