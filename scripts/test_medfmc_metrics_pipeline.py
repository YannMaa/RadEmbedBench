#!/usr/bin/env python3
"""Lightweight smoke test for MedFMC metric pipelines.

Generates mock tensors mimicking MedFMC .npz structure (ChestDR multilabel +
synthetic multiclass), runs the Meta-Baseline shot curve, the Wang linear-probe
shot curve + full-pool evaluation, and validates metric ranges.

Usage:
    uv run python scripts/test_medfmc_metrics_pipeline.py

Exits with code 1 if any metric is out of its valid range.
"""

from __future__ import annotations

import sys

import numpy as np

from radembedbench.evals.extrinsic.meta_baseline_wang import run_shot_curve
from radembedbench.evals.intrinsic.linear_separability_wang import (
    run_linear_probe_full_pool,
    run_linear_probe_shot_curve,
)


def _make_patient_split(
    centres: np.ndarray,
    n_patients_per_class: int,
    images_per_patient: int,
    seed: int,
    *,
    multiclass: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    n_classes, dim = centres.shape
    rng = np.random.default_rng(seed)

    embeddings, labels, patient_ids = [], [], []
    patient_counter = 0
    for cls_id, centre in enumerate(centres):
        for _ in range(n_patients_per_class):
            pid = f"patient_{seed}_{patient_counter:04d}"
            patient_counter += 1
            for _ in range(images_per_patient):
                noise = rng.standard_normal(dim).astype(np.float32) * 0.15
                embeddings.append(centre + noise)
                if multiclass:
                    labels.append(cls_id)
                else:
                    row = np.zeros(n_classes, dtype=np.float32)
                    row[cls_id] = 1.0
                    labels.append(row)
                patient_ids.append(pid)

    emb = np.vstack(embeddings).astype(np.float32)
    if multiclass:
        lab = np.array(labels, dtype=np.int64)
    else:
        lab = np.stack(labels).astype(np.float32)
    return emb, lab, patient_ids


def _check_range(name: str, value: float, low: float = 0.0, high: float = 1.0) -> None:
    if not (low <= value <= high):
        raise ValueError(f"{name}={value} out of range [{low}, {high}]")


def _check_non_negative(name: str, value: float) -> None:
    if value < 0.0:
        raise ValueError(f"{name}={value} must be non-negative")


def _print_shot_curve(title: str, curve: dict) -> None:
    print(f"\n=== {title} ===")
    for shot_key in sorted(curve.keys(), key=lambda k: int(k)):
        entry = curve[shot_key]
        parts = [f"shot={shot_key}"]
        if "map_mean" in entry:
            parts.append(f"mAP={entry['map_mean']:.4f}±{entry.get('map_std', 0):.4f}")
        if "accuracy_mean" in entry:
            parts.append(
                f"Acc={entry['accuracy_mean']:.4f}±{entry.get('accuracy_std', 0):.4f}"
            )
        if "auc_mean" in entry:
            parts.append(f"AUC={entry['auc_mean']:.4f}")
        if "n_support_images_mean" in entry:
            parts.append(f"n_support={entry['n_support_images_mean']:.1f}")
        if "compute_seconds_mean" in entry:
            parts.append(f"compute_s={entry['compute_seconds_mean']:.4f}")
        print("  " + " | ".join(parts))


def main() -> int:
    n_classes, dim = 4, 16
    centre_rng = np.random.default_rng(123)
    centres = centre_rng.standard_normal((n_classes, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    centres *= 10.0

    # ChestDR-like multilabel train/test split.
    train_emb, train_labels, train_pids = _make_patient_split(
        centres, n_patients_per_class=8, images_per_patient=2, seed=0, multiclass=False
    )
    test_emb, test_labels, _ = _make_patient_split(
        centres, n_patients_per_class=5, images_per_patient=1, seed=1, multiclass=False
    )

    print("MedFMC metrics pipeline smoke test")
    print(f"  train: {train_emb.shape}, test: {test_emb.shape}, classes: {n_classes}")

    meta_curve = run_shot_curve(
        train_emb,
        train_labels,
        train_pids,
        test_emb,
        test_labels,
        shot_counts=[1, 3],
        n_repeats=3,
        seed=0,
    )
    _print_shot_curve("Meta-Baseline (extrinsic)", meta_curve)

    for shot_key, entry in meta_curve.items():
        _check_range(f"meta[{shot_key}].map_mean", entry["map_mean"])
        _check_range(f"meta[{shot_key}].auc_mean", entry["auc_mean"])
        _check_non_negative(f"meta[{shot_key}].n_support_images_mean", entry["n_support_images_mean"])
        _check_non_negative(f"meta[{shot_key}].compute_seconds_mean", entry["compute_seconds_mean"])

    linear_multilabel_curve = run_linear_probe_shot_curve(
        train_emb,
        train_labels,
        train_pids,
        test_emb,
        test_labels,
        task_type="multilabel",
        shot_counts=[1, 3],
        n_repeats=3,
        seed=0,
    )
    _print_shot_curve("Linear probe multilabel shot curve (intrinsic)", linear_multilabel_curve)

    for shot_key, entry in linear_multilabel_curve.items():
        _check_range(f"linear_ml[{shot_key}].map_mean", entry["map_mean"])
        _check_range(f"linear_ml[{shot_key}].auc_mean", entry["auc_mean"])
        _check_non_negative(
            f"linear_ml[{shot_key}].n_support_images_mean", entry["n_support_images_mean"]
        )
        _check_non_negative(
            f"linear_ml[{shot_key}].compute_seconds_mean", entry["compute_seconds_mean"]
        )

    full_pool_ml = run_linear_probe_full_pool(
        train_emb, train_labels, test_emb, test_labels, task_type="multilabel", seed=0
    )
    print("\n=== Linear probe multilabel full pool (intrinsic) ===")
    print(
        f"  mAP={full_pool_ml['map']:.4f} | AUC={full_pool_ml['auc_macro']:.4f} | "
        f"n_support={full_pool_ml['n_support_images']:.0f} | "
        f"compute_s={full_pool_ml['compute_seconds']:.4f}"
    )
    _check_range("full_pool_ml.map", full_pool_ml["map"])
    _check_range("full_pool_ml.auc_macro", full_pool_ml["auc_macro"])
    _check_non_negative("full_pool_ml.compute_seconds", full_pool_ml["compute_seconds"])

    # Synthetic multiclass split (ColonPath/Retino-style).
    mc_train_emb, mc_train_labels, mc_train_pids = _make_patient_split(
        centres, n_patients_per_class=8, images_per_patient=1, seed=2, multiclass=True
    )
    mc_test_emb, mc_test_labels, _ = _make_patient_split(
        centres, n_patients_per_class=5, images_per_patient=1, seed=3, multiclass=True
    )

    linear_mc_curve = run_linear_probe_shot_curve(
        mc_train_emb,
        mc_train_labels,
        mc_train_pids,
        mc_test_emb,
        mc_test_labels,
        task_type="multiclass",
        shot_counts=[1, 3],
        n_repeats=3,
        seed=0,
    )
    _print_shot_curve("Linear probe multiclass shot curve (intrinsic)", linear_mc_curve)

    for shot_key, entry in linear_mc_curve.items():
        _check_range(f"linear_mc[{shot_key}].accuracy_mean", entry["accuracy_mean"])
        _check_range(f"linear_mc[{shot_key}].auc_mean", entry["auc_mean"])

    full_pool_mc = run_linear_probe_full_pool(
        mc_train_emb,
        mc_train_labels,
        mc_test_emb,
        mc_test_labels,
        task_type="multiclass",
        seed=0,
    )
    print("\n=== Linear probe multiclass full pool (intrinsic) ===")
    print(
        f"  Acc={full_pool_mc['accuracy']:.4f} | AUC={full_pool_mc['auc_macro']:.4f} | "
        f"n_support={full_pool_mc['n_support_images']:.0f} | "
        f"compute_s={full_pool_mc['compute_seconds']:.4f}"
    )
    _check_range("full_pool_mc.accuracy", full_pool_mc["accuracy"])
    _check_range("full_pool_mc.auc_macro", full_pool_mc["auc_macro"])

    print("\nAll MedFMC metric pipeline checks passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
