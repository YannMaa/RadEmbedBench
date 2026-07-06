"""MedFMC benchmark orchestrator (Wang et al. 2023 protocol, Meta-Baseline).

Thin, Hydra-free glue: takes pre-extracted train (support pool) and test
(fixed query set) embedding + label arrays in, calls into
``radembedbench.evals.extrinsic.meta_baseline_wang`` for the actual few-shot
sampling / centroid / prediction math, and returns a plain JSON-serialisable
results dict. No ``DictConfig`` is required — CLI parameter resolution
(paths, Hydra overrides) lives in ``scripts/run_medfmc.py``.

Pipeline:
    1. (caller) No global centering — raw representation distances are used
       directly for centroid computation (see ``configs/eval/medfmc.yaml``).
    2. For each shot count × n_repeats: sample a patient-wise support set
       from train, compute centroids, predict on the fixed test set.
    3. Aggregate mAP / AUC across repeats into a shot curve.
"""

from __future__ import annotations

import logging

import numpy as np

from radembedbench.evals.extrinsic.meta_baseline_wang import run_shot_curve

log = logging.getLogger(__name__)

_DEFAULT_SHOT_COUNTS = [1, 5, 10]


def run_medfmc_pipeline(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    train_patient_ids: list[str],
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    *,
    shot_counts: list[int] | None = None,
    n_repeats: int = 10,
    seed: int = 42,
) -> dict:
    """Run the full MedFMC Meta-Baseline shot-curve evaluation.

    Args:
        train_embeddings: (N_train, D) float32 — support pool embeddings.
        train_labels: (N_train, n_classes) float32 multi-label binary matrix.
        train_patient_ids: Length-N_train patient IDs for disjoint sampling.
        test_embeddings: (N_test, D) float32 — fixed official test embeddings.
        test_labels: (N_test, n_classes) float32 multi-label binary matrix.
        shot_counts: Shot counts to evaluate. Defaults to [1, 5, 10].
        n_repeats: Independent random repeats per shot count.
        seed: Base seed; repeat i uses seed + i.

    Returns:
        Dict with keys: 'n_train', 'n_test', 'n_classes', 'embedding_dim',
        'shot_curve' (dict keyed by shot count as str, see
        ``meta_baseline_wang.run_shot_curve`` for the inner schema).
    """
    train_embeddings = np.asarray(train_embeddings, dtype=np.float32)
    train_labels = np.asarray(train_labels, dtype=np.float32)
    test_embeddings = np.asarray(test_embeddings, dtype=np.float32)
    test_labels = np.asarray(test_labels, dtype=np.float32)

    shot_counts = list(shot_counts) if shot_counts is not None else list(_DEFAULT_SHOT_COUNTS)

    log.info(
        "MedFMC: train=%d, test=%d, n_classes=%d, shots=%s, repeats=%d",
        len(train_embeddings), len(test_embeddings), train_labels.shape[1],
        shot_counts, n_repeats,
    )

    shot_curve = run_shot_curve(
        train_embeddings=train_embeddings,
        train_labels=train_labels,
        train_patient_ids=list(train_patient_ids),
        test_embeddings=test_embeddings,
        test_labels=test_labels,
        shot_counts=shot_counts,
        n_repeats=n_repeats,
        seed=seed,
    )

    for n_shot in shot_counts:
        key = str(n_shot)
        if key in shot_curve:
            log.info(
                "%d-shot mAP: %.4f ± %.4f",
                n_shot, shot_curve[key]["map_mean"], shot_curve[key]["map_std"],
            )

    return {
        "n_train": len(train_embeddings),
        "n_test": len(test_embeddings),
        "n_classes": int(train_labels.shape[1]),
        "embedding_dim": int(train_embeddings.shape[1]),
        "shot_curve": shot_curve,
    }
