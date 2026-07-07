"""MedFMC Transfer-Learning linear probe — frozen backbone + linear FC (Wang et al. 2023).

Official intrinsic linear-separability metric for MedFMC: train only a linear
classifier (fully connected layer) on frozen embeddings while the backbone
representation stays fixed. This mirrors the paper's "Transfer learning
baseline" / "Fine-tuning (Linear Probing)" setup (Table 4).

**Approximation note:** Wang et al. train the FC layer with SGD/AdamW for 20
epochs on raw 384×384 images with augmentation (MMClassification). This
implementation fits ``sklearn`` logistic regression on pre-extracted frozen
embeddings — same linear-FC-on-frozen-features model family, but a
lighter/deterministic optimizer and no image augmentation (not possible on
cached vectors). The same approximation pattern is used for CBMIR in
``radembedbench.evals.extrinsic.linear_probe_denner``.

**Metrics (per Wang et al. "Evaluation metrics" section):**
- Multi-class (ColonPath, NeoJaundice, Retino): Accuracy (argmax softmax) + macro AUC.
- Multi-label (ChestDR, Endo): macro mAP + macro AUC.

**Not to be confused with:**
- ``extrinsic.meta_baseline_wang`` — cosine-centroid Meta-Baseline (few-shot), not a
  trained linear FC.
- ``add_metrics.linear_separability_tian`` — generic Tian et al. 2020 diagnostic
  (5-fold CV, AUC only).
- ``extrinsic.linear_probe_denner`` — CBMIR linear probe (AURPC/F1).

Reference: Wang et al. 2023 — Table 4, Transfer learning baseline.
"""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import LabelEncoder

from radembedbench.evals.extrinsic.mean_average_precision_wang import mean_average_precision
from radembedbench.evals.extrinsic.meta_baseline_wang import sample_support_set
from radembedbench.evals.extrinsic.per_class_auc_wang import per_class_auc

TaskType = Literal["multiclass", "multilabel"]

_DEFAULT_SHOT_COUNTS = [1, 5, 10]


def _as_float32(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32)


def _macro_auc_from_dict(auc_result: dict[str, float]) -> float:
    if not auc_result:
        return 0.0
    return float(np.mean(list(auc_result.values())))


def _to_multiclass_labels(labels: np.ndarray) -> np.ndarray:
    """Convert labels to integer class indices for multiclass training."""
    labels = np.asarray(labels)
    if labels.ndim == 1:
        return labels.astype(np.int64)
    return labels.argmax(axis=1).astype(np.int64)


def _fit_predict_multiclass(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    test_emb: np.ndarray,
    *,
    max_iter: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit logistic regression and return (y_pred, y_proba) on test set."""
    le = LabelEncoder()
    y_train = le.fit_transform(_to_multiclass_labels(train_y))
    clf = LogisticRegression(max_iter=max_iter, C=1.0, solver="lbfgs", random_state=seed)
    clf.fit(train_emb, y_train)
    y_pred = clf.predict(test_emb)
    y_proba = clf.predict_proba(test_emb)
    return y_pred, y_proba


def _fit_predict_multilabel(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    test_emb: np.ndarray,
    *,
    max_iter: int,
    seed: int,
) -> np.ndarray:
    """Fit OvR logistic regression and return (N_test, n_classes) scores."""
    train_y = _as_float32(train_y)
    clf = OneVsRestClassifier(
        LogisticRegression(max_iter=max_iter, C=1.0, solver="lbfgs", random_state=seed)
    )
    clf.fit(train_emb, train_y)
    return clf.predict_proba(test_emb).astype(np.float32)


def _evaluate_multiclass(
    test_labels: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    y_test = _to_multiclass_labels(test_labels)
    accuracy = float(accuracy_score(y_test, y_pred))
    # Align proba columns with encoded test labels for per-class AUC.
    le = LabelEncoder()
    le.fit(np.concatenate([y_test, y_pred]))
    n_classes = len(le.classes_)
    if y_proba.shape[1] == n_classes:
        y_bin = np.zeros((len(y_test), n_classes), dtype=np.float32)
        for i, cls in enumerate(y_test):
            col = int(np.where(le.classes_ == cls)[0][0])
            y_bin[i, col] = 1.0
        auc_macro = _macro_auc_from_dict(per_class_auc(y_bin, y_proba))
    else:
        auc_macro = 0.5
    return {"accuracy": accuracy, "auc_macro": auc_macro}


def _evaluate_multilabel(
    test_labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    test_labels = _as_float32(test_labels)
    map_val = mean_average_precision(test_labels, scores)["map"]
    auc_macro = _macro_auc_from_dict(per_class_auc(test_labels, scores))
    return {"map": map_val, "auc_macro": auc_macro}


def _run_probe_once(
    train_emb: np.ndarray,
    train_labels: np.ndarray,
    test_emb: np.ndarray,
    test_labels: np.ndarray,
    *,
    task_type: TaskType,
    max_iter: int,
    seed: int,
) -> tuple[dict[str, float], int, float]:
    """Fit linear probe once; return metrics, n_support_images, elapsed seconds."""
    train_emb = _as_float32(train_emb)
    test_emb = _as_float32(test_emb)
    n_support = int(len(train_emb))

    t0 = time.perf_counter()
    if task_type == "multiclass":
        y_pred, y_proba = _fit_predict_multiclass(
            train_emb, train_labels, test_emb, max_iter=max_iter, seed=seed
        )
        metrics = _evaluate_multiclass(test_labels, y_pred, y_proba)
    else:
        scores = _fit_predict_multilabel(
            train_emb, train_labels, test_emb, max_iter=max_iter, seed=seed
        )
        metrics = _evaluate_multilabel(test_labels, scores)
    elapsed = time.perf_counter() - t0

    return metrics, n_support, elapsed


def _build_train_dataset_adapter(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    train_patient_ids: list[str],
    *,
    task_type: TaskType,
):
    """Minimal FewShotDataset adapter for ``sample_support_set``."""
    n_train = len(train_embeddings)
    labels_arr = np.asarray(train_labels)

    if task_type == "multilabel":
        n_classes = labels_arr.shape[1]
        label_matrix = labels_arr.astype(np.float32)
    else:
        y_int = _to_multiclass_labels(labels_arr)
        n_classes = int(y_int.max()) + 1
        label_matrix = np.zeros((n_train, n_classes), dtype=np.float32)
        label_matrix[np.arange(n_train), y_int] = 1.0

    class _TrainOnlyDataset:
        def __len__(self) -> int:
            return n_train

        def get_patient_id(self, index: int) -> str:
            return train_patient_ids[index]

        def get_label(self, index: int) -> np.ndarray:
            return label_matrix[index]

        def get_embedding(self, index: int) -> np.ndarray:
            return train_embeddings[index]

        @property
        def label_names(self) -> list[str]:
            return [f"class_{i}" for i in range(n_classes)]

    return _TrainOnlyDataset()


def _aggregate_shot_results(
    repeats: list[dict[str, float]],
    n_support_images: list[int],
    compute_seconds: list[float],
    *,
    task_type: TaskType,
    n_shot: int,
) -> dict[str, float]:
    """Aggregate per-repeat probe results into one shot-count entry."""
    if not repeats:
        base: dict[str, float] = {
            "auc_mean": 0.0,
            "n_repeats": 0.0,
            "n_shot": float(n_shot),
            "n_support_images_mean": 0.0,
            "compute_seconds_mean": 0.0,
            "compute_seconds_std": 0.0,
        }
        if task_type == "multiclass":
            base["accuracy_mean"] = 0.0
            base["accuracy_std"] = 0.0
        else:
            base["map_mean"] = 0.0
            base["map_std"] = 0.0
        return base

    auc_vals = [r["auc_macro"] for r in repeats]
    out: dict[str, float] = {
        "auc_mean": float(np.mean(auc_vals)),
        "n_repeats": float(len(repeats)),
        "n_shot": float(n_shot),
        "n_support_images_mean": float(np.mean(n_support_images)),
        "compute_seconds_mean": float(np.mean(compute_seconds)),
        "compute_seconds_std": float(np.std(compute_seconds)),
    }
    if task_type == "multiclass":
        acc_vals = [r["accuracy"] for r in repeats]
        out["accuracy_mean"] = float(np.mean(acc_vals))
        out["accuracy_std"] = float(np.std(acc_vals))
    else:
        map_vals = [r["map"] for r in repeats]
        out["map_mean"] = float(np.mean(map_vals))
        out["map_std"] = float(np.std(map_vals))
    return out


def run_linear_probe_shot_curve(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    train_patient_ids: list[str],
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    *,
    task_type: TaskType,
    shot_counts: list[int] | None = None,
    n_repeats: int = 10,
    seed: int = 42,
    max_iter: int = 1000,
) -> dict[str, dict[str, float]]:
    """1/5/10-shot linear-FC probe curve (Table 4 per-shot rows).

    For each shot count and repeat: sample a patient-wise support set from the
    train split, fit a linear classifier on frozen support embeddings, and
    evaluate on the fixed official test split.

    Args:
        train_embeddings: (N_train, D) float32 support-pool embeddings.
        train_labels: (N_train, n_classes) multi-hot or (N_train,) integer labels.
        train_patient_ids: Patient IDs for disjoint shot sampling.
        test_embeddings: (N_test, D) float32 fixed test embeddings.
        test_labels: Test labels, same layout as train_labels.
        task_type: ``"multiclass"`` (Acc + AUC) or ``"multilabel"`` (mAP + AUC).
        shot_counts: Patient counts per class (default [1, 5, 10]).
        n_repeats: Independent random repeats per shot count.
        seed: Base RNG seed; repeat i uses seed + i.
        max_iter: Max iterations for logistic regression.

    Returns:
        Nested dict keyed by shot count (str). Each value contains
        ``accuracy_mean``/``accuracy_std`` (multiclass) or ``map_mean``/``map_std``
        (multilabel), plus ``auc_mean``, ``n_support_images_mean``,
        ``compute_seconds_mean``, ``compute_seconds_std``, ``n_repeats``, ``n_shot``.
    """
    train_embeddings = _as_float32(train_embeddings)
    train_labels = np.asarray(train_labels)
    test_embeddings = _as_float32(test_embeddings)
    test_labels = np.asarray(test_labels)

    if task_type == "multilabel" and train_labels.ndim != 2:
        raise ValueError("multilabel task_type requires train_labels shape (N, n_classes)")

    shot_counts = list(shot_counts) if shot_counts is not None else list(_DEFAULT_SHOT_COUNTS)
    dataset = _build_train_dataset_adapter(
        train_embeddings, train_labels, train_patient_ids, task_type=task_type
    )
    results: dict[str, dict[str, float]] = {}

    for n_shot in shot_counts:
        repeat_metrics: list[dict[str, float]] = []
        repeat_n_support: list[int] = []
        repeat_seconds: list[float] = []

        for repeat in range(n_repeats):
            support = sample_support_set(dataset, n_shot=n_shot, seed=seed + repeat)
            support_indices = [i for indices in support.values() for i in indices]
            if not support_indices:
                continue

            sup_emb = train_embeddings[support_indices]
            sup_labels = train_labels[support_indices]

            metrics, n_sup, elapsed = _run_probe_once(
                sup_emb,
                sup_labels,
                test_embeddings,
                test_labels,
                task_type=task_type,
                max_iter=max_iter,
                seed=seed + repeat,
            )
            repeat_metrics.append(metrics)
            repeat_n_support.append(n_sup)
            repeat_seconds.append(elapsed)

        results[str(n_shot)] = _aggregate_shot_results(
            repeat_metrics,
            repeat_n_support,
            repeat_seconds,
            task_type=task_type,
            n_shot=n_shot,
        )

    return results


def run_linear_probe_full_pool(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    *,
    task_type: TaskType,
    seed: int = 42,
    max_iter: int = 1000,
) -> dict[str, float]:
    """Single evaluation using the entire few-shot pool (Table 4 "Fine-tuning 20%" row).

    Fits the linear FC on **all** support-pool samples (e.g. the full
    ``train_20.txt`` split) and evaluates on the fixed test set.

    Returns:
        Multiclass: ``accuracy``, ``auc_macro``, ``n_support_images``,
        ``compute_seconds``.
        Multilabel: ``map``, ``auc_macro``, ``n_support_images``, ``compute_seconds``.
    """
    train_embeddings = _as_float32(train_embeddings)
    train_labels = np.asarray(train_labels)
    test_embeddings = _as_float32(test_embeddings)
    test_labels = np.asarray(test_labels)

    if task_type == "multilabel" and train_labels.ndim != 2:
        raise ValueError("multilabel task_type requires train_labels shape (N, n_classes)")

    metrics, n_support, elapsed = _run_probe_once(
        train_embeddings,
        train_labels,
        test_embeddings,
        test_labels,
        task_type=task_type,
        max_iter=max_iter,
        seed=seed,
    )
    out: dict[str, float] = {
        "auc_macro": metrics["auc_macro"],
        "n_support_images": float(n_support),
        "compute_seconds": elapsed,
    }
    if task_type == "multiclass":
        out["accuracy"] = metrics["accuracy"]
    else:
        out["map"] = metrics["map"]
    return out
