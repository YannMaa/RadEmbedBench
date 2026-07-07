"""Linear separability — stratified logistic probe macro AUC (Tian et al. 2020).

Label-free-space diagnostic: a frozen-embedding logistic probe evaluated by
cross-validated macro AUC, following the "good embedding" evaluation
philosophy of Tian et al. — distinct from the CBMIR-protocol linear probe in
``radembedbench.evals.extrinsic.linear_probe_denner`` (single train/test
split, AURPC + F1 metrics).

Reference:
    Tian et al. 2020 — Rethinking Few-Shot Image Classification: a Good
    Embedding Is All You Need? https://arxiv.org/abs/2003.11539
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from radembedbench.evals.add_metrics.base import MetricResult


def linear_separability(
    Z: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 0,
    max_iter: int = 1000,
) -> MetricResult:
    """Fit a stratified k-fold logistic regression probe and return macro AUC.

    Args:
        Z: Centered embedding matrix (N, D), float32.
        y: Integer class labels (N,).
        n_folds: Number of cross-validation folds.
        seed: RNG seed for fold splitting.
        max_iter: Maximum iterations for logistic regression solver.

    Returns:
        MetricResult with name='linear_separability_auc', value=mean macro AUC.
        Extras: 'std', 'n_classes'.
    """
    Z = np.asarray(Z, dtype=np.float32)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n_classes = len(le.classes_)

    # Use multi_class='ovr' for consistent AUC definition across binary and multi-class.
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    auc_scores: list[float] = []

    for train_idx, test_idx in skf.split(Z, y_enc):
        # multi_class parameter removed in sklearn >= 1.5; lbfgs defaults to OvR.
        clf = LogisticRegression(
            max_iter=max_iter, C=1.0, solver="lbfgs", random_state=seed
        )
        clf.fit(Z[train_idx], y_enc[train_idx])
        proba = clf.predict_proba(Z[test_idx])

        try:
            auc = roc_auc_score(
                y_enc[test_idx],
                proba,
                multi_class="ovr",
                average="macro",
            )
        except ValueError:
            # Fallback for folds with missing classes.
            auc = 0.5
        auc_scores.append(float(auc))

    mean_auc = float(np.mean(auc_scores))
    std_auc = float(np.std(auc_scores))

    return MetricResult(
        name="linear_separability_auc",
        value=mean_auc,
        extras={"std": std_auc, "n_classes": n_classes, "n_folds": n_folds},
    )
