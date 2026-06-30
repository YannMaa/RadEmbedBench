"""CBMIR evaluation functions.

Implements precision@k (micro and macro), kNN classification, linear probe
evaluation, and index-size ablation as described in Denner et al. 2025.

All functions operate on raw numpy arrays (no FAISS dependency required
unless building the index). Unit tests can call these functions directly
with synthetic in-memory arrays.

Reference: https://github.com/MIC-DKFZ/foundation-models-for-cbmir
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Precision @ k
# ---------------------------------------------------------------------------


def precision_at_k(
    retrieved_labels: np.ndarray,
    query_labels: np.ndarray,
    k: int,
) -> dict[str, float]:
    """Compute micro and macro Precision@k for single-label retrieval.

    Args:
        retrieved_labels: (N_query, K_max) integer label array. Column j is the
            label of the j-th retrieved gallery item for each query.
            Only the first min(k, K_max) columns are used.
        query_labels: (N_query,) integer ground-truth label for each query.
        k: Number of top retrievals to consider.

    Returns:
        Dict with 'micro' (sample-averaged) and 'macro' (class-averaged) P@k.
    """
    retrieved_labels = np.asarray(retrieved_labels, dtype=np.int64)
    query_labels = np.asarray(query_labels, dtype=np.int64)
    k_eff = min(k, retrieved_labels.shape[1])

    # Compute fraction of the top-k retrieved items that match the query label.
    # P@k = (# correctly retrieved) / k — not a binary hit indicator.
    top_k = retrieved_labels[:, :k_eff]  # (N_query, k_eff)
    matches = (top_k == query_labels[:, None]).astype(np.float32)  # (N_query, k_eff)
    correct = matches.sum(axis=1) / k_eff  # (N_query,) fractional precision

    # Micro: simple mean over all queries.
    micro = float(correct.mean())

    # Macro: mean P@k per unique class.
    class_precisions: dict[int, list[float]] = defaultdict(list)
    for i, cls in enumerate(query_labels):
        class_precisions[int(cls)].append(float(correct[i]))

    macro = float(np.mean([np.mean(vals) for vals in class_precisions.values()]))

    return {"micro": micro, "macro": macro}


# ---------------------------------------------------------------------------
# kNN classification
# ---------------------------------------------------------------------------


def knn_classify(
    gallery_embeddings: np.ndarray,
    gallery_labels: np.ndarray,
    query_embeddings: np.ndarray,
    query_labels: np.ndarray,
    k: int = 5,
) -> dict[str, float]:
    """kNN classifier evaluation using cosine distance.

    Args:
        gallery_embeddings: (N_gallery, D) float32, L2-normalized.
        gallery_labels: (N_gallery,) integer class labels.
        query_embeddings: (N_query, D) float32, L2-normalized.
        query_labels: (N_query,) integer class labels.
        k: Number of nearest neighbours.

    Returns:
        Dict with 'f1_macro' and 'aurpc' (macro area under precision-recall curve).
    """
    le = LabelEncoder()
    le.fit(np.concatenate([gallery_labels, query_labels]))
    y_train = le.transform(gallery_labels)
    y_test = le.transform(query_labels)
    n_classes = len(le.classes_)

    # Cosine distance = 1 − cosine similarity for unit vectors.
    knn = KNeighborsClassifier(n_neighbors=min(k, len(y_train) - 1), metric="cosine")
    knn.fit(gallery_embeddings, y_train)
    y_pred = knn.predict(query_embeddings)
    y_proba = knn.predict_proba(query_embeddings)

    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    # Macro AURPC: average precision for each class, then mean.
    aurpc = _macro_average_precision(y_test, y_proba, n_classes)

    return {"f1_macro": f1, "aurpc": aurpc}


def _macro_average_precision(
    y_true: np.ndarray, y_proba: np.ndarray, n_classes: int
) -> float:
    """Compute macro-averaged AURPC across all classes."""
    aps: list[float] = []
    for cls in range(n_classes):
        binary_true = (y_true == cls).astype(np.int32)
        if binary_true.sum() == 0:
            continue
        # Use probability for this class from the kNN estimator.
        if y_proba.shape[1] > cls:
            score = float(average_precision_score(binary_true, y_proba[:, cls]))
        else:
            score = 0.0
        aps.append(score)
    return float(np.mean(aps)) if aps else 0.0


# ---------------------------------------------------------------------------
# Linear probe evaluation
# ---------------------------------------------------------------------------


def linear_probe_eval(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    *,
    max_iter: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Logistic regression linear probe on frozen embeddings.

    Follows Denner et al. 2025: a single logistic regression classifier is
    trained on the gallery (train) embeddings and evaluated on the query
    (test) embeddings. No cross-validation — one train/test split is used.

    Args:
        train_embeddings: (N_train, D) float32.
        train_labels: (N_train,) integer class labels.
        test_embeddings: (N_test, D) float32.
        test_labels: (N_test,) integer class labels.
        max_iter: Maximum solver iterations.
        seed: RNG seed for reproducibility.

    Returns:
        Dict with 'aurpc' (macro) and 'f1_macro'.
    """
    le = LabelEncoder()
    le.fit(np.concatenate([train_labels, test_labels]))
    y_train = le.transform(train_labels)
    y_test = le.transform(test_labels)
    n_classes = len(le.classes_)

    clf = LogisticRegression(max_iter=max_iter, C=1.0, solver="lbfgs", random_state=seed)
    clf.fit(train_embeddings, y_train)

    y_pred = clf.predict(test_embeddings)
    y_proba = clf.predict_proba(test_embeddings)

    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    aurpc = _macro_average_precision(y_test, y_proba, n_classes)

    return {"aurpc": aurpc, "f1_macro": f1}


# ---------------------------------------------------------------------------
# Index-size ablation
# ---------------------------------------------------------------------------


def index_size_ablation(
    gallery_embeddings: np.ndarray,
    gallery_labels: np.ndarray,
    query_embeddings: np.ndarray,
    query_labels: np.ndarray,
    sizes: list[int],
    k: int = 1,
    seed: int = 0,
) -> dict[int, dict[str, float]]:
    """Vary the gallery size and record P@k for each configuration.

    For each size n, subsample at most n images per class from the gallery
    and evaluate P@k against the full query set. This reproduces the
    index-size ablation from Denner et al. 2025 (Section 4.3).

    Args:
        gallery_embeddings: (N_gallery, D) float32, L2-normalized.
        gallery_labels: (N_gallery,) integer labels.
        query_embeddings: (N_query, D) float32, L2-normalized.
        query_labels: (N_query,) integer labels.
        sizes: List of gallery sizes (samples per class) to evaluate.
        k: Top-k for precision computation.
        seed: RNG seed for subsampling.

    Returns:
        Dict mapping each size to its precision_at_k result dict.
    """
    from radembedbench.benchmarks.cbmir.index import CosineIndex

    rng = np.random.default_rng(seed)
    results: dict[int, dict[str, float]] = {}
    unique_classes = np.unique(gallery_labels)

    for n_per_class in sizes:
        # Subsample gallery: at most n_per_class images per class.
        keep_indices: list[int] = []
        for cls in unique_classes:
            cls_indices = np.where(gallery_labels == cls)[0]
            chosen = rng.choice(
                cls_indices,
                size=min(n_per_class, len(cls_indices)),
                replace=False,
            )
            keep_indices.extend(chosen.tolist())

        sub_emb = gallery_embeddings[keep_indices]
        sub_labels = gallery_labels[keep_indices]

        # Build FAISS index and retrieve top-k.
        index = CosineIndex.from_embeddings(sub_emb)
        k_eff = min(k, len(sub_emb))
        _, top_indices = index.query(query_embeddings, k=k_eff)
        retrieved_labels = sub_labels[top_indices]

        results[n_per_class] = precision_at_k(retrieved_labels, query_labels, k=k)

    return results
