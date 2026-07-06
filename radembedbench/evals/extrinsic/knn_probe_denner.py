"""kNN classification probe for the CBMIR benchmark (Denner et al. 2025).

Reference: https://github.com/MIC-DKFZ/foundation-models-for-cbmir
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder


def _macro_average_precision(y_true: np.ndarray, y_proba: np.ndarray, n_classes: int) -> float:
    """Compute macro-averaged AURPC (area under precision-recall curve) across classes."""
    aps: list[float] = []
    for cls in range(n_classes):
        binary_true = (y_true == cls).astype(np.int32)
        if binary_true.sum() == 0:
            continue
        if y_proba.shape[1] > cls:
            score = float(average_precision_score(binary_true, y_proba[:, cls]))
        else:
            score = 0.0
        aps.append(score)
    return float(np.mean(aps)) if aps else 0.0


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
