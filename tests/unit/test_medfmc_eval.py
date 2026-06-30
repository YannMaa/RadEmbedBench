"""Unit tests for radembedbench.benchmarks.medfmc.few_shot and .evaluate.

All tests use synthetic in-memory data — no real images, no disk I/O.
Tests are written before implementation (TDD) and define the exact contract
that few_shot.py and evaluate.py must satisfy.
"""

from __future__ import annotations

import numpy as np
import pytest

RNG = np.random.default_rng(7)

# ---------------------------------------------------------------------------
# Synthetic dataset helpers
# ---------------------------------------------------------------------------


class _SyntheticFewShotDataset:
    """Minimal in-memory stand-in for MedFMCChestDataset for few-shot tests.

    Each "patient" owns a fixed number of images. Multi-label binary labels
    simulate the 19-class ChestDR setup (here reduced to n_classes).
    """

    def __init__(
        self,
        n_patients: int = 50,
        images_per_patient: int = 3,
        n_classes: int = 4,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is None:
            rng = RNG
        self.n_classes = n_classes
        total = n_patients * images_per_patient
        self._patient_ids: list[str] = [
            f"patient_{p:04d}" for p in range(n_patients) for _ in range(images_per_patient)
        ]
        # Assign each patient a unique predominant class to enable clear few-shot sampling.
        patient_classes = rng.integers(0, n_classes, size=n_patients)
        labels = []
        for p in range(n_patients):
            for _ in range(images_per_patient):
                row = np.zeros(n_classes, dtype=np.float32)
                row[patient_classes[p]] = 1.0
                labels.append(row)
        self._labels = np.stack(labels)
        self._embeddings = rng.standard_normal((total, 32)).astype(np.float32)

    def __len__(self) -> int:
        return len(self._patient_ids)

    def get_patient_id(self, index: int) -> str:
        return self._patient_ids[index]

    def get_label(self, index: int) -> np.ndarray:
        return self._labels[index]

    def get_embedding(self, index: int) -> np.ndarray:
        return self._embeddings[index]

    @property
    def label_names(self) -> list[str]:
        return [f"class_{i}" for i in range(self.n_classes)]


# ---------------------------------------------------------------------------
# T3.1: sample_support_set
# ---------------------------------------------------------------------------


class TestSampleSupportSet:
    def _get_fn(self):
        from radembedbench.benchmarks.medfmc.few_shot import sample_support_set

        return sample_support_set

    def test_respects_shot_count(self) -> None:
        """Support set must contain exactly n_shot patients per class."""
        sample_support_set = self._get_fn()
        ds = _SyntheticFewShotDataset(n_patients=60, n_classes=4)
        support = sample_support_set(ds, n_shot=3, seed=0)
        # support is a dict: {class_idx: list_of_sample_indices}
        for cls_indices in support.values():
            # Count unique patients, not images.
            unique_patients = {ds.get_patient_id(i) for i in cls_indices}
            assert len(unique_patients) == 3

    def test_support_query_patient_disjoint(self) -> None:
        """No patient ID must appear in both support and the remaining (query) set."""
        sample_support_set = self._get_fn()
        ds = _SyntheticFewShotDataset(n_patients=60, n_classes=4)
        support = sample_support_set(ds, n_shot=2, seed=1)
        support_patient_ids = {
            ds.get_patient_id(i) for indices in support.values() for i in indices
        }
        all_patient_ids = {ds.get_patient_id(i) for i in range(len(ds))}
        query_patient_ids = all_patient_ids - support_patient_ids
        assert len(support_patient_ids & query_patient_ids) == 0

    def test_reproducible_with_same_seed(self) -> None:
        """Same seed must produce identical support sets."""
        sample_support_set = self._get_fn()
        ds = _SyntheticFewShotDataset()
        s1 = sample_support_set(ds, n_shot=2, seed=99)
        s2 = sample_support_set(ds, n_shot=2, seed=99)
        for cls in s1:
            assert sorted(s1[cls]) == sorted(s2[cls])

    def test_different_seeds_produce_different_sets(self) -> None:
        sample_support_set = self._get_fn()
        ds = _SyntheticFewShotDataset(n_patients=80)
        s1 = sample_support_set(ds, n_shot=2, seed=0)
        s2 = sample_support_set(ds, n_shot=2, seed=1)
        # At least one class must differ between the two draws.
        differs = any(sorted(s1.get(c, [])) != sorted(s2.get(c, [])) for c in s1)
        assert differs


# ---------------------------------------------------------------------------
# T3.2: compute_class_centroids
# ---------------------------------------------------------------------------


class TestComputeClassCentroids:
    def test_centroids_are_unit_norm(self) -> None:
        """Class centroids must be L2-normalized (required for cosine predict)."""
        from radembedbench.benchmarks.medfmc.few_shot import compute_class_centroids

        rng = np.random.default_rng(2)
        n_classes, n_support, dim = 4, 5, 32
        embeddings = rng.standard_normal((n_classes * n_support, dim)).astype(np.float32)
        labels = np.repeat(np.arange(n_classes), n_support)
        centroids = compute_class_centroids(embeddings, labels)
        norms = np.linalg.norm(centroids, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_centroids_shape(self) -> None:
        from radembedbench.benchmarks.medfmc.few_shot import compute_class_centroids

        rng = np.random.default_rng(3)
        n_classes, n_support, dim = 6, 3, 16
        embeddings = rng.standard_normal((n_classes * n_support, dim)).astype(np.float32)
        labels = np.repeat(np.arange(n_classes), n_support)
        centroids = compute_class_centroids(embeddings, labels)
        assert centroids.shape == (n_classes, dim)

    def test_identical_support_centroid_equals_sample(self) -> None:
        """When all support embeddings for a class are identical, centroid = that embedding."""
        from radembedbench.benchmarks.medfmc.few_shot import compute_class_centroids

        vec = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        embeddings = np.tile(vec, (3, 1))
        labels = np.zeros(3, dtype=np.int64)
        centroids = compute_class_centroids(embeddings, labels)
        np.testing.assert_allclose(centroids[0], vec[0], atol=1e-6)


# ---------------------------------------------------------------------------
# T3.3: cosine_predict
# ---------------------------------------------------------------------------


class TestCosinePredict:
    def test_output_shape(self) -> None:
        """cosine_predict must return (N_query, N_classes) float32 scores."""
        from radembedbench.benchmarks.medfmc.few_shot import cosine_predict

        rng = np.random.default_rng(4)
        n_query, n_classes, dim = 30, 6, 32
        query_emb = rng.standard_normal((n_query, dim)).astype(np.float32)
        centroids = rng.standard_normal((n_classes, dim)).astype(np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        scores = cosine_predict(query_emb, centroids)
        assert scores.shape == (n_query, n_classes)

    def test_scores_in_valid_range(self) -> None:
        """Scores must be in [0, 1] (sigmoid of cosine similarity)."""
        from radembedbench.benchmarks.medfmc.few_shot import cosine_predict

        rng = np.random.default_rng(5)
        query_emb = rng.standard_normal((50, 32)).astype(np.float32)
        centroids = rng.standard_normal((4, 32)).astype(np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        scores = cosine_predict(query_emb, centroids)
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)

    def test_highest_score_matches_nearest_centroid(self) -> None:
        """Query closest to centroid k must have highest score for class k."""
        from radembedbench.benchmarks.medfmc.few_shot import cosine_predict

        n_classes, dim = 4, 64
        rng = np.random.default_rng(6)
        # Orthogonal unit centroids.
        centroids = np.eye(n_classes, dim, dtype=np.float32)
        # Query points are the centroid directions with small noise.
        queries = centroids + rng.standard_normal((n_classes, dim)).astype(np.float32) * 0.01
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        scores = cosine_predict(queries, centroids)
        predicted = np.argmax(scores, axis=1)
        np.testing.assert_array_equal(predicted, np.arange(n_classes))


# ---------------------------------------------------------------------------
# T3.4: mean_average_precision
# ---------------------------------------------------------------------------


class TestMeanAveragePrecision:
    def test_perfect_ranking_gives_map_one(self) -> None:
        """Perfect score ordering for each positive class must yield mAP == 1.0."""
        from radembedbench.benchmarks.medfmc.evaluate import mean_average_precision

        n, n_classes = 20, 3
        y_true = np.zeros((n, n_classes), dtype=np.float32)
        y_score = np.zeros((n, n_classes), dtype=np.float32)
        # Each sample is positive for exactly one class.
        for i in range(n):
            cls = i % n_classes
            y_true[i, cls] = 1.0
            y_score[i, cls] = 1.0  # Perfect confidence.
        result = mean_average_precision(y_true, y_score)
        assert result["map"] == pytest.approx(1.0, abs=1e-5)

    def test_random_scores_give_low_map(self) -> None:
        """Random score ordering should produce mAP close to class prevalence (random baseline)."""
        from radembedbench.benchmarks.medfmc.evaluate import mean_average_precision

        rng = np.random.default_rng(10)
        n, n_classes = 200, 5
        y_true = (rng.random((n, n_classes)) > 0.8).astype(np.float32)
        y_score = rng.random((n, n_classes)).astype(np.float32)
        result = mean_average_precision(y_true, y_score)
        # mAP for random scores ≈ prevalence (~0.2); should be well below 0.5.
        assert result["map"] < 0.5

    def test_map_returns_dict_with_required_keys(self) -> None:
        from radembedbench.benchmarks.medfmc.evaluate import mean_average_precision

        y_true = np.eye(4, dtype=np.float32)
        y_score = np.eye(4, dtype=np.float32)
        result = mean_average_precision(y_true, y_score)
        assert "map" in result


# ---------------------------------------------------------------------------
# T3.5: per_class_auc
# ---------------------------------------------------------------------------


class TestPerClassAuc:
    def test_returns_entry_for_every_class(self) -> None:
        """Output dict must contain one AUC value per label column."""
        from radembedbench.benchmarks.medfmc.evaluate import per_class_auc

        n_classes = 5
        rng = np.random.default_rng(11)
        y_true = (rng.random((100, n_classes)) > 0.7).astype(np.float32)
        y_score = rng.random((100, n_classes)).astype(np.float32)
        result = per_class_auc(y_true, y_score)
        assert len(result) == n_classes

    def test_perfect_classifier_auc_one(self) -> None:
        """A perfect per-class classifier must achieve AUC == 1.0 for each class."""
        from radembedbench.benchmarks.medfmc.evaluate import per_class_auc

        n, n_classes = 50, 3
        y_true = np.zeros((n, n_classes), dtype=np.float32)
        y_score = np.zeros((n, n_classes), dtype=np.float32)
        for i in range(n):
            cls = i % n_classes
            y_true[i, cls] = 1.0
            y_score[i, cls] = 1.0
        result = per_class_auc(y_true, y_score)
        for auc_val in result.values():
            assert auc_val == pytest.approx(1.0, abs=1e-5)

    def test_auc_values_in_valid_range(self) -> None:
        from radembedbench.benchmarks.medfmc.evaluate import per_class_auc

        rng = np.random.default_rng(12)
        y_true = (rng.random((80, 4)) > 0.6).astype(np.float32)
        y_score = rng.random((80, 4)).astype(np.float32)
        result = per_class_auc(y_true, y_score)
        for auc_val in result.values():
            assert 0.0 <= auc_val <= 1.0
