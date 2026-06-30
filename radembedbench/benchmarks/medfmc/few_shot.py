"""Meta-Baseline few-shot classification for MedFMC ChestDR.

Implements patient-wise support-set sampling, class-centroid computation,
cosine-similarity prediction, and the full shot-curve evaluation loop.

The Meta-Baseline (Tian et al. 2020) classifies query images by computing
cosine similarity to L2-normalized class centroids built from the support set.
This is equivalent to nearest-centroid classification in cosine space.

Reference: Wang et al. 2023 (MedFMC) — Section 3 (Evaluation Protocol).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Protocol

import numpy as np

# ---------------------------------------------------------------------------
# Protocol interface for datasets used in few-shot sampling
# ---------------------------------------------------------------------------


class FewShotDataset(Protocol):
    """Minimal interface required by few_shot functions.

    Any dataset class that implements these three methods can be used.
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
    embeddings: np.ndarray,
    labels: np.ndarray,
    patient_ids: list[str],
    shot_counts: list[int],
    n_repeats: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full Meta-Baseline shot curve for MedFMC.

    For each shot count and repeat, samples a support set, computes centroids,
    predicts on the remaining test set, and records mAP + per-class AUC.

    Args:
        embeddings: (N, D) float32 — pre-extracted embeddings for all samples.
        labels: (N, n_classes) float32 — multi-label binary label matrix.
        patient_ids: Length-N list of patient IDs (for patient-disjoint sampling).
        shot_counts: List of shot counts to evaluate (e.g. [1, 5, 10]).
        n_repeats: Number of independent random repeats per shot count.
        seed: Base seed; each repeat uses seed + repeat_index.

    Returns:
        Nested dict: {shot_count: {'map_mean': ..., 'map_std': ...,
                                    'auc_mean': ..., 'auc_std': ...,
                                    'repeats': [...]}}
    """
    from radembedbench.benchmarks.medfmc.evaluate import mean_average_precision, per_class_auc

    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    n_samples, n_classes = labels.shape

    # Build a minimal dataset-like object for sample_support_set.
    class _InMemoryDataset:
        def __init__(self) -> None:
            # Map each sample to its dominant class for support sampling.
            self._dominant = np.argmax(labels, axis=1)

        def __len__(self) -> int:
            return n_samples

        def get_patient_id(self, index: int) -> str:
            return patient_ids[index]

        def get_label(self, index: int) -> np.ndarray:
            return labels[index]

        def get_embedding(self, index: int) -> np.ndarray:
            return embeddings[index]

        @property
        def label_names(self) -> list[str]:
            return [f"class_{i}" for i in range(n_classes)]

    dataset = _InMemoryDataset()
    results: dict[str, Any] = {}

    for n_shot in shot_counts:
        repeat_maps: list[float] = []
        repeat_aucs: list[dict[str, float]] = []

        for repeat in range(n_repeats):
            current_seed = seed + repeat
            support = sample_support_set(dataset, n_shot=n_shot, seed=current_seed)

            # Collect support and query indices.
            support_indices_all = [i for indices in support.values() for i in indices]
            support_set = set(support_indices_all)
            query_indices = [i for i in range(n_samples) if i not in support_set]

            if len(query_indices) == 0:
                continue

            # Build support embeddings and labels (using dominant class as integer label).
            sup_emb = embeddings[support_indices_all]
            sup_cls = np.array(
                [cls for cls, indices in support.items() for _ in indices], dtype=np.int64
            )

            centroids = compute_class_centroids(sup_emb, sup_cls)
            query_emb = embeddings[query_indices]
            query_labels_multi = labels[query_indices]

            # Predict scores.
            scores = cosine_predict(query_emb, centroids)

            # Evaluate mAP and AUC.
            map_result = mean_average_precision(query_labels_multi, scores)
            auc_result = per_class_auc(query_labels_multi, scores)
            repeat_maps.append(map_result["map"])
            repeat_aucs.append(auc_result)

        results[str(n_shot)] = {
            "map_mean": float(np.mean(repeat_maps)) if repeat_maps else 0.0,
            "map_std": float(np.std(repeat_maps)) if repeat_maps else 0.0,
            "auc_mean": float(
                np.mean([np.mean(list(a.values())) for a in repeat_aucs])
            ) if repeat_aucs else 0.0,
            "n_repeats": len(repeat_maps),
            "n_shot": n_shot,
        }

    return results
