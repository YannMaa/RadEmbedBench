"""Intrinsic embedding-space geometry metrics for Stream 1 analysis.

All functions operate on centered, float32 numpy arrays (output of
preprocessing.center()). Apply preprocessing BEFORE calling these functions.

Metric overview:
    rankme                  — Effective rank (Garrido et al. 2023)
    isoscore                — Isotropy via covariance spectrum (Rudman et al. 2022)
    isotropy_mu             — Isotropy via random projections (Mu & Viswanath 2018)
    hubness_stats           — N_k skewness (Radovanović et al. 2010)
    linear_separability     — Stratified logistic probe macro AUC (Tian et al. 2020)
    class_separation        — Davies-Bouldin + silhouette
    healthy_path_separation — Binary cluster separation margin (this thesis)

References:
    Garrido et al. 2023 — RankMe: Assessing the downstream performance of pretrained
        self-supervised representations by their rank.
    Rudman et al. 2022 — IsoScore: Measuring the uniformity of embedding space utilization.
    Mu & Viswanath 2018 — All-but-the-Top: Simple and effective postprocessing for word
        representations.
    Radovanović et al. 2010 — Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import davies_bouldin_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from radembedbench.evals.intrinsic.base import MetricResult

if TYPE_CHECKING:
    pass

# Minimum sample count required for reliable RankMe estimation (Garrido et al. 2023).
_RANKME_MIN_N = 25_600


# ---------------------------------------------------------------------------
# RankMe — effective rank
# ---------------------------------------------------------------------------


def rankme(Z: np.ndarray) -> MetricResult:
    """Compute the effective rank of the embedding matrix.

    Effective rank is defined as exp(H(p)) where H is the entropy of the
    singular-value probability distribution p_i = sigma_i / sum(sigma).
    A higher value indicates that the embedding space uses more dimensions
    evenly (better representational capacity).

    Args:
        Z: Centered embedding matrix (N, D), float32. Must be centered before
           calling (apply preprocessing.center() first).

    Returns:
        MetricResult with name='rankme', value=effective_rank. Extras contain
        'n_samples' and a 'low_n_warning' flag if N < 25,600.

    References:
        Garrido et al. 2023 (https://arxiv.org/abs/2210.01871)
    """
    Z = np.asarray(Z, dtype=np.float32)
    n_samples = Z.shape[0]

    low_n_warning = n_samples < _RANKME_MIN_N
    if low_n_warning:
        warnings.warn(
            f"RankMe computed on N={n_samples} samples (recommended ≥ {_RANKME_MIN_N}). "
            "Effective rank estimate may be unreliable.",
            UserWarning,
            stacklevel=2,
        )

    # Singular values via thin SVD (memory-efficient for large N).
    singular_values = np.linalg.svd(Z, compute_uv=False)
    # Normalize to a probability distribution.
    sv_sum = singular_values.sum()
    if sv_sum < 1e-12:
        return MetricResult(name="rankme", value=1.0, extras={"n_samples": n_samples})

    p = singular_values / sv_sum
    # Clamp near-zero probabilities to avoid log(0).
    p = np.clip(p, 1e-10, None)
    entropy = -np.sum(p * np.log(p))
    effective_rank = float(np.exp(entropy))

    return MetricResult(
        name="rankme",
        value=effective_rank,
        extras={"n_samples": n_samples, "low_n_warning": low_n_warning},
    )


# ---------------------------------------------------------------------------
# IsoScore — isotropy via covariance spectrum
# ---------------------------------------------------------------------------


def isoscore(Z: np.ndarray) -> MetricResult:
    """Compute IsoScore: how uniformly the covariance spectrum is distributed.

    IsoScore measures how close the embedding covariance matrix is to a
    scaled identity (isotropic). Score of 1.0 = perfectly isotropic;
    0.0 = rank-1 (all variance on one axis).

    Args:
        Z: Centered embedding matrix (N, D), float32.

    Returns:
        MetricResult with name='isoscore', value ∈ [0, 1].

    References:
        Rudman et al. 2022 (https://arxiv.org/abs/2210.02885)
    """
    Z = np.asarray(Z, dtype=np.float32)
    n, d = Z.shape

    # Compute empirical covariance matrix (D×D).
    cov = (Z.T @ Z) / (n - 1)

    # Eigenvalues of the covariance matrix (all non-negative for PSD matrix).
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.maximum(eigenvalues, 0.0)  # Clip numerical negatives.

    ev_sum = eigenvalues.sum()
    if ev_sum < 1e-12:
        return MetricResult(name="isoscore", value=0.0)

    # Normalize to a probability distribution over d eigenvalues.
    p = eigenvalues / ev_sum
    p = np.clip(p, 1e-10, None)

    # IsoScore = exp(entropy(p)) / d — normalized by maximum possible entropy.
    # Maximum entropy = log(d) when all eigenvalues are equal.
    entropy = -np.sum(p * np.log(p))
    np.log(d) if d > 1 else 1.0
    score = float(np.exp(entropy) / d)

    return MetricResult(name="isoscore", value=min(score, 1.0))


# ---------------------------------------------------------------------------
# isotropy_mu — Mu & Viswanath 2018 partition function isotropy
# ---------------------------------------------------------------------------


def isotropy_mu(Z: np.ndarray, *, n_directions: int = 512, seed: int = 0) -> MetricResult:
    """Compute the Mu & Viswanath (2018) directional isotropy score.

    Estimates the fraction of random projection directions d for which the
    partition function Z(d) is above the minimum. A higher score indicates
    that more directions carry roughly equal embedding mass (more isotropic).

    Args:
        Z: L2-normalized centered embedding matrix (N, D), float32.
        n_directions: Number of random unit vectors to sample.
        seed: RNG seed for reproducibility.

    Returns:
        MetricResult with name='isotropy_mu', value ∈ [0, 1].

    References:
        Mu & Viswanath 2018 (https://arxiv.org/abs/1702.01417)
    """
    Z = np.asarray(Z, dtype=np.float32)
    _n, d = Z.shape
    rng = np.random.default_rng(seed)

    # Sample random unit vectors.
    directions = rng.standard_normal((n_directions, d)).astype(np.float32)
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions /= np.maximum(norms, 1e-12)

    # Partition function: Z(u) = (1/N) * sum_i exp(u^T z_i).
    # Use log-sum-exp for numerical stability.
    log_partition = np.array(
        [np.log(np.mean(np.exp(np.clip(Z @ d, -30, 30)))) for d in directions],
        dtype=np.float64,
    )

    # Isotropy = min(Z(u)) / max(Z(u)) across sampled directions.
    # Isotropic distribution → all partition functions equal → ratio = 1.0.
    # Rank-1 / anisotropic → one direction dominates → ratio near 0.
    min_lp = log_partition.min()
    max_lp = log_partition.max()
    if max_lp - min_lp < 1e-8:
        return MetricResult(name="isotropy_mu", value=1.0)

    # Transform from log-space: exp(min_lp) / exp(max_lp) = exp(min - max).
    score = float(np.exp(min_lp - max_lp))
    return MetricResult(name="isotropy_mu", value=float(np.clip(score, 0.0, 1.0)))


# ---------------------------------------------------------------------------
# Hubness statistics
# ---------------------------------------------------------------------------


def hubness_stats(Z: np.ndarray, *, k: int = 10) -> MetricResult:
    """Compute N_k occurrence distribution and its skewness (hubness measure).

    For each embedding z, N_k(z) counts how many other embeddings have z in
    their k-nearest-neighbour list. High skewness S_{N_k} > 1.5 indicates
    that a few "hub" embeddings dominate the neighbourhood structure, which
    degrades retrieval quality.

    Args:
        Z: L2-normalized centered embedding matrix (N, D), float32.
            Rows should be unit-norm for cosine-equivalent distances.
        k: Neighbourhood size.

    Returns:
        MetricResult with name='hubness_skewness', value=skewness S_{N_k}.
        Extras: 'k_occurrence_mean', 'k_occurrence_std', 'hub_count' (N_k > 2k).

    References:
        Radovanović et al. 2010, JMLR.
    """
    from scipy.stats import skew

    Z = np.asarray(Z, dtype=np.float32)
    n = Z.shape[0]
    k = min(k, n - 1)

    # Compute cosine similarity matrix via dot product (assumes unit-norm rows).
    # For large N, use batched computation to avoid N×N memory.
    k_occurrence = np.zeros(n, dtype=np.int64)

    batch_size = min(512, n)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = Z[start:end]  # (batch, D)
        # Cosine similarity between batch and all embeddings.
        sims = batch @ Z.T  # (batch, N)
        # Exclude self-similarity by setting diagonal to -inf.
        for i, global_i in enumerate(range(start, end)):
            sims[i, global_i] = -np.inf
        # Find k nearest neighbours (top-k indices by similarity).
        top_k_indices = np.argpartition(sims, -k, axis=1)[:, -k:]
        # Increment occurrence count for each neighbour.
        for indices in top_k_indices:
            k_occurrence[indices] += 1

    s_nk = float(skew(k_occurrence))
    hub_count = int(np.sum(k_occurrence > 2 * k))

    return MetricResult(
        name="hubness_skewness",
        value=s_nk,
        extras={
            "k_occurrence_mean": float(k_occurrence.mean()),
            "k_occurrence_std": float(k_occurrence.std()),
            "hub_count": hub_count,
            "k": k,
        },
    )


# ---------------------------------------------------------------------------
# Linear separability — logistic probe macro AUC
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Class separation — Davies-Bouldin + silhouette
# ---------------------------------------------------------------------------


def class_separation(
    Z: np.ndarray,
    y: np.ndarray,
    *,
    max_samples_silhouette: int = 5000,
    seed: int = 0,
) -> MetricResult:
    """Compute Davies-Bouldin index and cosine silhouette score.

    Args:
        Z: Centered embedding matrix (N, D), float32.
        y: Integer class labels (N,).
        max_samples_silhouette: Subsample for silhouette if N is large
            (silhouette is O(N²)).
        seed: RNG seed for subsampling.

    Returns:
        MetricResult with name='class_separation'.
        Value = silhouette score (higher = better).
        Extras: 'davies_bouldin' (lower = better), 'silhouette'.
    """
    Z = np.asarray(Z, dtype=np.float32)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Davies-Bouldin index (uses Euclidean distance internally).
    db_score = float(davies_bouldin_score(Z, y_enc))

    # Silhouette with cosine metric. Subsample if needed to bound O(N²) cost.
    rng = np.random.default_rng(seed)
    if Z.shape[0] > max_samples_silhouette:
        idx = rng.choice(Z.shape[0], size=max_samples_silhouette, replace=False)
        Z_sub, y_sub = Z[idx], y_enc[idx]
    else:
        Z_sub, y_sub = Z, y_enc

    sil_score = float(silhouette_score(Z_sub, y_sub, metric="cosine"))

    return MetricResult(
        name="class_separation",
        value=sil_score,
        extras={"davies_bouldin": db_score, "silhouette": sil_score},
    )


# ---------------------------------------------------------------------------
# Healthy vs. pathological separation
# ---------------------------------------------------------------------------


def healthy_path_separation(Z: np.ndarray, y_binary: np.ndarray) -> MetricResult:
    """Compute the separation between healthy and pathological embedding clusters.

    All distances are computed as cosine distances (1 − cosine similarity).
    Assumes Z is L2-normalized before calling (use preprocessing.l2_normalize
    after centering for geometry metrics, or just after centering).

    Args:
        Z: L2-normalized centered embedding matrix (N, D), float32.
        y_binary: Binary label array (N,), where 0 = healthy and 1 = pathological.

    Returns:
        MetricResult with name='healthy_path_separation'.
        Value = separation_margin (positive = separated; target > 0.10).
        Extras: 'inter_centroid_cosine', 'intra_healthy_cosine',
                'intra_pathological_cosine', 'separation_margin'.
    """
    Z = np.asarray(Z, dtype=np.float32)
    y_binary = np.asarray(y_binary, dtype=np.int64)

    mask_h = y_binary == 0
    mask_p = y_binary == 1

    Z_h = Z[mask_h]
    Z_p = Z[mask_p]

    # Compute cluster centroids and normalize them.
    centroid_h = Z_h.mean(axis=0)
    centroid_p = Z_p.mean(axis=0)
    ch_norm = np.linalg.norm(centroid_h)
    cp_norm = np.linalg.norm(centroid_p)
    if ch_norm < 1e-12 or cp_norm < 1e-12:
        return MetricResult(name="healthy_path_separation", value=0.0)

    centroid_h_n = centroid_h / ch_norm
    centroid_p_n = centroid_p / cp_norm

    # Inter-centroid cosine similarity.
    inter_cosine = float(centroid_h_n @ centroid_p_n)

    # Mean pairwise cosine similarity within each cluster (approximated via centroid).
    # Full pairwise is O(N²); centroid-based approximation scales linearly.
    intra_h = float(np.mean(Z_h @ centroid_h_n))
    intra_p = float(np.mean(Z_p @ centroid_p_n))

    # Separation margin = inter-centroid cosine distance − max intra-cluster similarity.
    # Positive margin means cluster centres are farther apart than clusters are wide.
    margin = float((1.0 - inter_cosine) - max(1.0 - intra_h, 1.0 - intra_p))

    return MetricResult(
        name="healthy_path_separation",
        value=margin,
        extras={
            "inter_centroid_cosine": inter_cosine,
            "intra_healthy_cosine": intra_h,
            "intra_pathological_cosine": intra_p,
            "separation_margin": margin,
        },
    )
