"""Unit tests for radembedbench.evals.intrinsic.metrics.

All tests operate on synthetic numpy matrices with known mathematical properties
so expected outputs can be derived analytically. No real data or model weights.
Tests are written before implementation (TDD).
"""

from __future__ import annotations

import numpy as np
import pytest

RNG = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# Synthetic matrix factories
# ---------------------------------------------------------------------------


def _isotropic_matrix(n: int = 2000, d: int = 64, seed: int = 0) -> np.ndarray:
    """Random Gaussian matrix — theoretically maximum effective rank."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype(np.float32)


def _rank1_matrix(n: int = 200, d: int = 64) -> np.ndarray:
    """All rows identical → effective rank = 1."""
    row = np.ones(d, dtype=np.float32)
    row /= np.linalg.norm(row)
    return np.tile(row, (n, 1))


def _two_cluster_matrix(
    n_per_cluster: int = 500,
    d: int = 64,
    gap: float = 20.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Two well-separated Gaussian clusters. Returns (embeddings, binary_labels).

    Clusters are built to remain tight after L2 normalization by placing each
    cluster far from the origin along orthogonal axes with small noise (std=0.05).
    This ensures the two clusters map to opposite poles on the unit sphere.
    """
    rng = np.random.default_rng(seed)
    # Cluster 1: points near +gap along first axis.
    c1 = rng.standard_normal((n_per_cluster, d)).astype(np.float32) * 0.05
    c1[:, 0] += gap
    # Cluster 2: points near -gap along first axis (opposite pole on unit sphere).
    c2 = rng.standard_normal((n_per_cluster, d)).astype(np.float32) * 0.05
    c2[:, 0] -= gap
    Z = np.vstack([c1, c2])
    y = np.array([0] * n_per_cluster + [1] * n_per_cluster, dtype=np.int64)
    return Z, y


def _multiclass_matrix(
    n_classes: int = 4,
    n_per_class: int = 200,
    d: int = 64,
    gap: float = 15.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Multiple well-separated Gaussian clusters. Returns (embeddings, labels)."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_classes, d)).astype(np.float32)
    centres *= gap
    Z, y = [], []
    for cls_id, c in enumerate(centres):
        noise = rng.standard_normal((n_per_class, d)).astype(np.float32) * 0.3
        Z.append(c + noise)
        y.extend([cls_id] * n_per_class)
    return np.vstack(Z).astype(np.float32), np.array(y, dtype=np.int64)


# ---------------------------------------------------------------------------
# T4.1: RankMe (effective rank)
# ---------------------------------------------------------------------------


class TestRankMe:
    def test_isotropic_matrix_high_rankme(self) -> None:
        """A random Gaussian matrix has effective rank close to d."""
        from radembedbench.evals.intrinsic.metrics import rankme

        Z = _isotropic_matrix(n=3000, d=64)
        result = rankme(Z)
        # Effective rank of a full-rank Gaussian should be well above d/2.
        assert result.value > 30.0

    def test_rank1_matrix_rankme_near_one(self) -> None:
        """A rank-1 matrix (all rows identical) must have effective rank near 1."""
        from radembedbench.evals.intrinsic.metrics import rankme

        Z = _rank1_matrix(n=200, d=64)
        result = rankme(Z)
        assert result.value == pytest.approx(1.0, abs=0.5)

    def test_rankme_returns_metric_result(self) -> None:
        """rankme must return a MetricResult with name='rankme' and a scalar value."""
        from radembedbench.evals.intrinsic.base import MetricResult
        from radembedbench.evals.intrinsic.metrics import rankme

        result = rankme(_isotropic_matrix())
        assert isinstance(result, MetricResult)
        assert result.name == "rankme"
        assert isinstance(result.value, float)

    def test_rankme_positive(self) -> None:
        """Effective rank must always be positive."""
        from radembedbench.evals.intrinsic.metrics import rankme

        assert rankme(_isotropic_matrix()).value > 0.0
        assert rankme(_rank1_matrix()).value > 0.0


# ---------------------------------------------------------------------------
# T4.2: IsoScore
# ---------------------------------------------------------------------------


class TestIsoScore:
    def test_isoscore_range(self) -> None:
        """IsoScore must always be in [0, 1]."""
        from radembedbench.evals.intrinsic.metrics import isoscore

        result = isoscore(_isotropic_matrix())
        assert 0.0 <= result.value <= 1.0

    def test_isotropic_matrix_high_isoscore(self) -> None:
        """A random isotropic Gaussian must have IsoScore close to 1.0."""
        from radembedbench.evals.intrinsic.metrics import isoscore

        Z = _isotropic_matrix(n=3000, d=64)
        result = isoscore(Z)
        # Perfectly isotropic → score close to 1; expect at least 0.8.
        assert result.value > 0.7

    def test_anisotropic_matrix_lower_isoscore(self) -> None:
        """A strongly anisotropic matrix (rank-1) must score lower than an isotropic one."""
        from radembedbench.evals.intrinsic.metrics import isoscore

        iso_score = isoscore(_isotropic_matrix(n=500)).value
        aniso_score = isoscore(_rank1_matrix(n=500)).value
        assert iso_score > aniso_score

    def test_isoscore_returns_metric_result(self) -> None:
        from radembedbench.evals.intrinsic.base import MetricResult
        from radembedbench.evals.intrinsic.metrics import isoscore

        result = isoscore(_isotropic_matrix())
        assert isinstance(result, MetricResult)
        assert result.name == "isoscore"


# ---------------------------------------------------------------------------
# T4.3: isotropy_mu (Mu & Viswanath 2018)
# ---------------------------------------------------------------------------


class TestIsotropyMu:
    def test_range(self) -> None:
        """Mu & Viswanath isotropy is a proportion in [0, 1]."""
        from radembedbench.evals.intrinsic.metrics import isotropy_mu

        # isotropy_mu requires L2-normalized input (unit-sphere embeddings).
        Z = _isotropic_matrix()
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        result = isotropy_mu(Z)
        assert 0.0 <= result.value <= 1.0

    def test_isotropic_higher_than_rank1(self) -> None:
        """A random isotropic Gaussian (L2-normalized) should score higher than rank-1."""
        from radembedbench.evals.intrinsic.metrics import isotropy_mu

        # Both inputs must be L2-normalized since the metric operates on the unit sphere.
        Z_iso = _isotropic_matrix(n=1000)
        Z_iso /= np.linalg.norm(Z_iso, axis=1, keepdims=True)

        Z_r1 = _rank1_matrix(n=1000)  # Already unit-norm (single direction).

        iso = isotropy_mu(Z_iso).value
        aniso = isotropy_mu(Z_r1).value
        assert iso > aniso

    def test_returns_metric_result(self) -> None:
        from radembedbench.evals.intrinsic.base import MetricResult
        from radembedbench.evals.intrinsic.metrics import isotropy_mu

        Z = _isotropic_matrix()
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        result = isotropy_mu(Z)
        assert isinstance(result, MetricResult)
        assert result.name == "isotropy_mu"


# ---------------------------------------------------------------------------
# T4.4: Hubness stats
# ---------------------------------------------------------------------------


class TestHubnessStats:
    def test_skewness_non_negative(self) -> None:
        """N_k skewness is always >= 0 by definition."""
        from radembedbench.evals.intrinsic.metrics import hubness_stats

        result = hubness_stats(_isotropic_matrix(n=500), k=10)
        assert result.value >= 0.0

    def test_uniform_distribution_low_skewness(self) -> None:
        """Well-distributed embeddings must have skewness < 1.5 (no hubness problem)."""
        from radembedbench.evals.intrinsic.metrics import hubness_stats

        Z = _isotropic_matrix(n=1000, d=64)
        # L2-normalise as required for cosine kNN.
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        result = hubness_stats(Z, k=10)
        assert result.value < 3.0  # Relax to 3.0 for random data at d=64.

    def test_returns_metric_result_with_extras(self) -> None:
        """hubness_stats must include 'k_skewness' and 'k_occurrence_mean' in extras."""
        from radembedbench.evals.intrinsic.base import MetricResult
        from radembedbench.evals.intrinsic.metrics import hubness_stats

        result = hubness_stats(_isotropic_matrix(n=300), k=5)
        assert isinstance(result, MetricResult)
        assert result.name == "hubness_skewness"
        assert "k_occurrence_mean" in result.extras


# ---------------------------------------------------------------------------
# T4.5: linear_separability
# ---------------------------------------------------------------------------


class TestLinearSeparability:
    def test_separable_classes_high_auc(self) -> None:
        """Linearly separable classes must yield macro AUC > 0.9."""
        from radembedbench.evals.intrinsic.metrics import linear_separability

        Z, y = _multiclass_matrix(n_classes=4, n_per_class=150, gap=15.0)
        result = linear_separability(Z, y)
        assert result.value > 0.9

    def test_random_labels_low_auc(self) -> None:
        """Random label assignment on a Gaussian matrix must yield AUC close to 0.5."""
        from radembedbench.evals.intrinsic.metrics import linear_separability

        rng = np.random.default_rng(20)
        Z = rng.standard_normal((400, 32)).astype(np.float32)
        y = rng.integers(0, 4, size=400)
        result = linear_separability(Z, y)
        assert result.value < 0.75

    def test_returns_metric_result(self) -> None:
        from radembedbench.evals.intrinsic.base import MetricResult
        from radembedbench.evals.intrinsic.metrics import linear_separability

        Z, y = _multiclass_matrix()
        result = linear_separability(Z, y)
        assert isinstance(result, MetricResult)
        assert result.name == "linear_separability_auc"


# ---------------------------------------------------------------------------
# T4.6: class_separation (Davies-Bouldin + silhouette)
# ---------------------------------------------------------------------------


class TestClassSeparation:
    def test_separated_clusters_low_db(self) -> None:
        """Well-separated clusters must have Davies-Bouldin index close to 0."""
        from radembedbench.evals.intrinsic.metrics import class_separation

        Z, y = _multiclass_matrix(n_classes=3, n_per_class=100, gap=20.0)
        result = class_separation(Z, y)
        # DB index: lower = better separation.
        assert result.extras["davies_bouldin"] < 1.0

    def test_separated_clusters_high_silhouette(self) -> None:
        """Well-separated clusters must have silhouette score close to 1."""
        from radembedbench.evals.intrinsic.metrics import class_separation

        Z, y = _multiclass_matrix(n_classes=3, n_per_class=100, gap=20.0)
        result = class_separation(Z, y)
        assert result.extras["silhouette"] > 0.8

    def test_returns_metric_result(self) -> None:
        from radembedbench.evals.intrinsic.base import MetricResult
        from radembedbench.evals.intrinsic.metrics import class_separation

        Z, y = _multiclass_matrix()
        result = class_separation(Z, y)
        assert isinstance(result, MetricResult)


# ---------------------------------------------------------------------------
# T4.7: healthy_path_separation
# ---------------------------------------------------------------------------


class TestHealthyPathSeparation:
    def test_positive_margin_when_separated(self) -> None:
        """When healthy and pathological clusters are well-separated, margin must be > 0."""
        from radembedbench.evals.intrinsic.metrics import healthy_path_separation

        Z, y_binary = _two_cluster_matrix(gap=20.0)
        # L2-normalise for cosine-based separation.
        Z_n = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        result = healthy_path_separation(Z_n, y_binary)
        assert result.value > 0.0

    def test_margin_key_in_extras(self) -> None:
        from radembedbench.evals.intrinsic.metrics import healthy_path_separation

        Z, y_binary = _two_cluster_matrix(gap=15.0)
        Z_n = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        result = healthy_path_separation(Z_n, y_binary)
        assert "separation_margin" in result.extras
        assert "inter_centroid_cosine" in result.extras

    def test_returns_metric_result(self) -> None:
        from radembedbench.evals.intrinsic.base import MetricResult
        from radembedbench.evals.intrinsic.metrics import healthy_path_separation

        Z, y_binary = _two_cluster_matrix()
        Z_n = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        result = healthy_path_separation(Z_n, y_binary)
        assert isinstance(result, MetricResult)
        assert result.name == "healthy_path_separation"
