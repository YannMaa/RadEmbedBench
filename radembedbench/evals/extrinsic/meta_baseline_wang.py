"""Meta-Baseline few-shot classification for MedFMC ChestDR (Wang et al. 2023).

Implements patient-wise support-set sampling, class-centroid computation,
cosine-similarity prediction, and the full shot-curve evaluation loop.

The Meta-Baseline (Tian et al. 2020) classifies query images by computing
cosine similarity to L2-normalized class centroids built from the support set.
This is equivalent to nearest-centroid classification in cosine space.

Protocol (matches the actual MedFMC few-shot evaluation, not a same-pool
split): the support set is sampled patient-wise from the **train** split
only; every repeat evaluates against the **same fixed official test split**
(``test_WithLabel.txt``, embedded separately — see
``configs/data/medfmc_chest_test.yaml``). Train and test patients are
disjoint dataset splits, so no explicit train/query overlap-exclusion is
needed at sampling time — this is a deliberate change from an earlier
same-pool-with-exclusion implementation, which deviated from the published
protocol.

Reference: Wang et al. 2023 (MedFMC) — Section 3 (Evaluation Protocol).
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Protocol

import numpy as np

from radembedbench.evals.extrinsic.mean_average_precision_wang import mean_average_precision
from radembedbench.evals.extrinsic.per_class_auc_wang import per_class_auc

# ---------------------------------------------------------------------------
# Protocol interface for datasets used in few-shot sampling
# ---------------------------------------------------------------------------


class FewShotDataset(Protocol):
    """Minimal interface required by ``sample_support_set``.

    Any dataset (or lightweight in-memory adapter) implementing these
    methods can be used — ``run_shot_curve`` builds one internally around a
    plain pre-extracted embedding matrix.
    """

    def __len__(self) -> int: ...

    def get_patient_id(self, index: int) -> str: ...

    def get_label(self, index: int) -> np.ndarray: ...

    def get_embedding(self, index: int) -> np.ndarray: ...

    @property
    def label_names(self) -> list[str]: ...


# ---------------------------------------------------------------------------
# Support-set sampling
# ---------------------------------------------------------------------------


def sample_support_set(
    dataset: FewShotDataset,
    n_shot: int,
    seed: int,
) -> dict[int, list[int]]:
    """Sample a patient-wise few-shot support set.

    For each class, selects n_shot unique patients and includes ALL images
    from those patients in the support set. This matches the MedFMC protocol
    where "1-shot" means 1 patient (not 1 image).

    Args:
        dataset: Dataset implementing FewShotDataset protocol.
        n_shot: Number of unique patients to include per class.
        seed: RNG seed for reproducibility.

    Returns:
        Dict mapping class_index → list of sample indices in the support set.
        The returned indices are disjoint across classes (each sample appears
        in at most one class's support set, using dominant-class assignment).
    """
    rng = np.random.default_rng(seed)
    n_samples = len(dataset)
    n_classes = len(dataset.label_names)

    # Group sample indices by patient ID.
    patient_to_indices: dict[str, list[int]] = defaultdict(list)
    for i in range(n_samples):
        patient_to_indices[dataset.get_patient_id(i)].append(i)

    # Assign each patient to their "dominant" class (highest label value).
    patient_dominant_class: dict[str, int] = {}
    for patient_id, indices in patient_to_indices.items():
        # Aggregate labels across patient images and pick the dominant class.
        label_sums = np.zeros(n_classes, dtype=np.float32)
        for i in indices:
            label_sums += dataset.get_label(i)
        dominant = int(np.argmax(label_sums))
        patient_dominant_class[patient_id] = dominant

    # Group patients by dominant class.
    class_to_patients: dict[int, list[str]] = defaultdict(list)
    for patient_id, cls in patient_dominant_class.items():
        class_to_patients[cls].append(patient_id)

    # Sample n_shot patients per class.
    support: dict[int, list[int]] = {}
    for cls in range(n_classes):
        available = class_to_patients.get(cls, [])
        if len(available) == 0:
            continue
        n_sample = min(n_shot, len(available))
        # Shuffle and pick first n_sample patients.
        chosen_patients = rng.choice(available, size=n_sample, replace=False).tolist()
        indices: list[int] = []
        for patient_id in chosen_patients:
            indices.extend(patient_to_indices[patient_id])
        support[cls] = indices

    return support


# ---------------------------------------------------------------------------
# Class centroid computation
# ---------------------------------------------------------------------------


def compute_class_centroids(
    support_embeddings: np.ndarray,
    support_labels: np.ndarray,
) -> np.ndarray:
    """Compute L2-normalized class centroids from support-set embeddings.

    Each centroid is the mean of all support embeddings for a class,
    then L2-normalized to the unit sphere.

    Args:
        support_embeddings: (N_support, D) float32 embedding matrix.
        support_labels: (N_support,) integer class indices.

    Returns:
        (N_classes, D) float32 array of L2-normalized centroids.
        Classes are indexed 0..max(support_labels).
    """
    support_embeddings = np.asarray(support_embeddings, dtype=np.float32)
    support_labels = np.asarray(support_labels, dtype=np.int64)
    n_classes = int(support_labels.max()) + 1
    d = support_embeddings.shape[1]

    centroids = np.zeros((n_classes, d), dtype=np.float32)
    for cls in range(n_classes):
        mask = support_labels == cls
        if mask.sum() > 0:
            centroids[cls] = support_embeddings[mask].mean(axis=0)

    # L2-normalize each centroid to enable cosine-similarity prediction.
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (centroids / norms).astype(np.float32)


# ---------------------------------------------------------------------------
# Cosine-similarity prediction
# ---------------------------------------------------------------------------


def cosine_predict(
    query_embeddings: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    """Predict multi-label scores using cosine similarity to class centroids.

    Args:
        query_embeddings: (N_query, D) float32.
        centroids: (N_classes, D) float32, L2-normalized.

    Returns:
        (N_query, N_classes) float32 scores in [0, 1] (sigmoid of cosine sim).
    """
    query_embeddings = np.asarray(query_embeddings, dtype=np.float32)
    centroids = np.asarray(centroids, dtype=np.float32)

    # Normalize query embeddings for cosine computation.
    q_norms = np.linalg.norm(query_embeddings, axis=1, keepdims=True)
    q_norms = np.where(q_norms < 1e-12, 1.0, q_norms)
    q_unit = query_embeddings / q_norms

    # Cosine similarity: (N_query, D) @ (D, N_classes) → (N_query, N_classes).
    cosine_sims = q_unit @ centroids.T

    # Apply sigmoid so scores are in [0, 1] for BCE-compatible multi-label prediction.
    return (1.0 / (1.0 + np.exp(-cosine_sims))).astype(np.float32)


# ---------------------------------------------------------------------------
# Shot-curve evaluation loop
# ---------------------------------------------------------------------------


def run_shot_curve(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    train_patient_ids: list[str],
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    shot_counts: list[int],
    n_repeats: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full Meta-Baseline shot curve for MedFMC.

    For each shot count and repeat: sample a support set **from the train
    split**, compute class centroids, predict on the **fixed official test
    split**, and record mAP + per-class AUC. This is the actual MedFMC
    protocol — support and query come from disjoint, pre-defined dataset
    splits, not from repeat-specific exclusion within a single pool.

    Args:
        train_embeddings: (N_train, D) float32 — embeddings for the train
            (support pool) split, e.g. from ``train_20.txt``.
        train_labels: (N_train, n_classes) float32 — multi-label binary
            matrix for the train split.
        train_patient_ids: Length-N_train list of patient IDs, for
            patient-disjoint support sampling.
        test_embeddings: (N_test, D) float32 — embeddings for the official
            held-out test split (``test_WithLabel.txt``). Identical across
            all shot counts and repeats.
        test_labels: (N_test, n_classes) float32 — multi-label binary matrix
            for the test split.
        shot_counts: List of shot counts to evaluate (e.g. [1, 5, 10]).
        n_repeats: Number of independent random repeats per shot count
            (only the support-set draw varies between repeats).
        seed: Base seed; each repeat uses seed + repeat_index.

    Returns:
        Nested dict: {shot_count: {'map_mean': ..., 'map_std': ...,
                                    'auc_mean': ..., 'n_repeats': ...,
                                    'n_shot': ..., 'n_support_images_mean': ...,
                                    'compute_seconds_mean': ...,
                                    'compute_seconds_std': ...}}
    """
    train_embeddings = np.asarray(train_embeddings, dtype=np.float32)
    train_labels = np.asarray(train_labels, dtype=np.float32)
    test_embeddings = np.asarray(test_embeddings, dtype=np.float32)
    test_labels = np.asarray(test_labels, dtype=np.float32)
    n_train, n_classes = train_labels.shape

    # Minimal dataset-like adapter over the pre-extracted train embeddings —
    # satisfies FewShotDataset for sample_support_set() without requiring the
    # original MedFMCChestDataset object (decouples this function from I/O).
    class _TrainOnlyDataset:
        def __len__(self) -> int:
            return n_train

        def get_patient_id(self, index: int) -> str:
            return train_patient_ids[index]

        def get_label(self, index: int) -> np.ndarray:
            return train_labels[index]

        def get_embedding(self, index: int) -> np.ndarray:
            return train_embeddings[index]

        @property
        def label_names(self) -> list[str]:
            return [f"class_{i}" for i in range(n_classes)]

    dataset = _TrainOnlyDataset()
    results: dict[str, Any] = {}

    for n_shot in shot_counts:
        repeat_maps: list[float] = []
        repeat_aucs: list[dict[str, float]] = []
        repeat_n_support: list[int] = []
        repeat_seconds: list[float] = []

        for repeat in range(n_repeats):
            current_seed = seed + repeat
            support = sample_support_set(dataset, n_shot=n_shot, seed=current_seed)

            support_indices_all = [i for indices in support.values() for i in indices]
            if not support_indices_all:
                continue

            sup_emb = train_embeddings[support_indices_all]
            sup_cls = np.array(
                [cls for cls, indices in support.items() for _ in indices], dtype=np.int64
            )

            t0 = time.perf_counter()
            centroids = compute_class_centroids(sup_emb, sup_cls)

            # Every repeat scores the SAME fixed test set — support and query
            # are drawn from disjoint dataset splits (train vs. test), so no
            # per-repeat exclusion of query indices is required.
            scores = cosine_predict(test_embeddings, centroids)
            elapsed = time.perf_counter() - t0

            map_result = mean_average_precision(test_labels, scores)
            auc_result = per_class_auc(test_labels, scores)
            repeat_maps.append(map_result["map"])
            repeat_aucs.append(auc_result)
            repeat_n_support.append(len(support_indices_all))
            repeat_seconds.append(elapsed)

        results[str(n_shot)] = {
            "map_mean": float(np.mean(repeat_maps)) if repeat_maps else 0.0,
            "map_std": float(np.std(repeat_maps)) if repeat_maps else 0.0,
            "auc_mean": float(
                np.mean([np.mean(list(a.values())) for a in repeat_aucs])
            )
            if repeat_aucs
            else 0.0,
            "n_repeats": len(repeat_maps),
            "n_shot": n_shot,
            "n_support_images_mean": float(np.mean(repeat_n_support))
            if repeat_n_support
            else 0.0,
            "compute_seconds_mean": float(np.mean(repeat_seconds))
            if repeat_seconds
            else 0.0,
            "compute_seconds_std": float(np.std(repeat_seconds)) if repeat_seconds else 0.0,
        }

    return results
