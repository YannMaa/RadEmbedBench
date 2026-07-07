"""Linear probe evaluation for the CBMIR benchmark (Denner et al. 2025).

A single logistic regression classifier is trained on the gallery (train)
embeddings and evaluated once on the query (test) embeddings — no
cross-validation. Distinct from the CV-based
``radembedbench.evals.add_metrics.linear_separability_tian`` diagnostic
(same underlying model family, different protocol and purpose).

Reference: https://github.com/MIC-DKFZ/foundation-models-for-cbmir
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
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
