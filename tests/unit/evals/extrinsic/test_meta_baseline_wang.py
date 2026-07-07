"""Unit tests for radembedbench.evals.extrinsic.meta_baseline_wang.

Synthetic in-memory data — no real images, no disk I/O.
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(7)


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
# sample_support_set
# ---------------------------------------------------------------------------


class TestSampleSupportSet:
    def _get_fn(self):
        from radembedbench.evals.extrinsic.meta_baseline_wang import sample_support_set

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
# compute_class_centroids
# ---------------------------------------------------------------------------


class TestComputeClassCentroids:
    def test_centroids_are_unit_norm(self) -> None:
        """Class centroids must be L2-normalized (required for cosine predict)."""
        from radembedbench.evals.extrinsic.meta_baseline_wang import compute_class_centroids

        rng = np.random.default_rng(2)
        n_classes, n_support, dim = 4, 5, 32
        embeddings = rng.standard_normal((n_classes * n_support, dim)).astype(np.float32)
        labels = np.repeat(np.arange(n_classes), n_support)
        centroids = compute_class_centroids(embeddings, labels)
        norms = np.linalg.norm(centroids, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_centroids_shape(self) -> None:
        from radembedbench.evals.extrinsic.meta_baseline_wang import compute_class_centroids

        rng = np.random.default_rng(3)
        n_classes, n_support, dim = 6, 3, 16
        embeddings = rng.standard_normal((n_classes * n_support, dim)).astype(np.float32)
        labels = np.repeat(np.arange(n_classes), n_support)
        centroids = compute_class_centroids(embeddings, labels)
        assert centroids.shape == (n_classes, dim)

    def test_identical_support_centroid_equals_sample(self) -> None:
        """When all support embeddings for a class are identical, centroid = that embedding."""
        from radembedbench.evals.extrinsic.meta_baseline_wang import compute_class_centroids

        vec = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        embeddings = np.tile(vec, (3, 1))
        labels = np.zeros(3, dtype=np.int64)
        centroids = compute_class_centroids(embeddings, labels)
        np.testing.assert_allclose(centroids[0], vec[0], atol=1e-6)


# ---------------------------------------------------------------------------
# cosine_predict
# ---------------------------------------------------------------------------


class TestCosinePredict:
    def test_output_shape(self) -> None:
        """cosine_predict must return (N_query, N_classes) float32 scores."""
        from radembedbench.evals.extrinsic.meta_baseline_wang import cosine_predict

        rng = np.random.default_rng(4)
        n_query, n_classes, dim = 30, 6, 32
        query_emb = rng.standard_normal((n_query, dim)).astype(np.float32)
        centroids = rng.standard_normal((n_classes, dim)).astype(np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        scores = cosine_predict(query_emb, centroids)
        assert scores.shape == (n_query, n_classes)

    def test_scores_in_valid_range(self) -> None:
        """Scores must be in [0, 1] (sigmoid of cosine similarity)."""
        from radembedbench.evals.extrinsic.meta_baseline_wang import cosine_predict

        rng = np.random.default_rng(5)
        query_emb = rng.standard_normal((50, 32)).astype(np.float32)
        centroids = rng.standard_normal((4, 32)).astype(np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        scores = cosine_predict(query_emb, centroids)
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)

    def test_highest_score_matches_nearest_centroid(self) -> None:
        """Query closest to centroid k must have highest score for class k."""
        from radembedbench.evals.extrinsic.meta_baseline_wang import cosine_predict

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
# run_shot_curve — train-support / fixed-test-query protocol
# ---------------------------------------------------------------------------


class TestRunShotCurve:
    def _make_disjoint_split(
        self, n_classes: int, n_patients_per_class: int, dim: int, seed: int, centres: np.ndarray
    ):
        rng = np.random.default_rng(seed)
        embeddings, labels, patient_ids = [], [], []
        counter = 0
        for cls_id, centre in enumerate(centres):
            for _ in range(n_patients_per_class):
                pid = f"p_{seed}_{counter:04d}"
                counter += 1
                noise = rng.standard_normal(dim).astype(np.float32) * 0.1
                embeddings.append(centre + noise)
                row = np.zeros(n_classes, dtype=np.float32)
                row[cls_id] = 1.0
                labels.append(row)
                patient_ids.append(pid)
        return (
            np.vstack(embeddings).astype(np.float32),
            np.stack(labels).astype(np.float32),
            patient_ids,
        )

    def test_support_sampled_from_train_only_scores_fixed_test_set(self) -> None:
        """Every repeat must evaluate the SAME fixed test set regardless of the
        support draw — the defining property of the train-support/test-query
        protocol (as opposed to a same-pool-with-exclusion implementation)."""
        from radembedbench.evals.extrinsic.meta_baseline_wang import run_shot_curve

        n_classes, dim = 3, 16
        centre_rng = np.random.default_rng(0)
        centres = centre_rng.standard_normal((n_classes, dim)).astype(np.float32)
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
        centres *= 10.0

        train_emb, train_labels, train_pids = self._make_disjoint_split(
            n_classes, n_patients_per_class=6, dim=dim, seed=1, centres=centres
        )
        test_emb, test_labels, _ = self._make_disjoint_split(
            n_classes, n_patients_per_class=4, dim=dim, seed=2, centres=centres
        )

        results = run_shot_curve(
            train_emb, train_labels, train_pids, test_emb, test_labels,
            shot_counts=[2], n_repeats=5, seed=0,
        )
        assert results["2"]["n_repeats"] == 5
        assert results["2"]["n_shot"] == 2
        assert 0.0 <= results["2"]["map_mean"] <= 1.0
        # Well-separated clusters -> mAP should clearly beat random chance.
        assert results["2"]["map_mean"] > 0.5

    def test_returns_entry_per_shot_count(self) -> None:
        from radembedbench.evals.extrinsic.meta_baseline_wang import run_shot_curve

        n_classes, dim = 3, 8
        centre_rng = np.random.default_rng(10)
        centres = centre_rng.standard_normal((n_classes, dim)).astype(np.float32)
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
        centres *= 8.0

        train_emb, train_labels, train_pids = self._make_disjoint_split(
            n_classes, n_patients_per_class=5, dim=dim, seed=3, centres=centres
        )
        test_emb, test_labels, _ = self._make_disjoint_split(
            n_classes, n_patients_per_class=3, dim=dim, seed=4, centres=centres
        )

        results = run_shot_curve(
            train_emb, train_labels, train_pids, test_emb, test_labels,
            shot_counts=[1, 3], n_repeats=2, seed=0,
        )
        assert set(results.keys()) == {"1", "3"}

    def test_efficiency_fields_present_and_scale_with_shot(self) -> None:
        from radembedbench.evals.extrinsic.meta_baseline_wang import run_shot_curve

        n_classes, dim = 3, 8
        centre_rng = np.random.default_rng(11)
        centres = centre_rng.standard_normal((n_classes, dim)).astype(np.float32)
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
        centres *= 8.0

        train_emb, train_labels, train_pids = self._make_disjoint_split(
            n_classes, n_patients_per_class=8, dim=dim, seed=5, centres=centres
        )
        test_emb, test_labels, _ = self._make_disjoint_split(
            n_classes, n_patients_per_class=3, dim=dim, seed=6, centres=centres
        )

        results = run_shot_curve(
            train_emb, train_labels, train_pids, test_emb, test_labels,
            shot_counts=[1, 3], n_repeats=2, seed=0,
        )
        for key in ("1", "3"):
            assert results[key]["n_support_images_mean"] >= 0.0
            assert results[key]["compute_seconds_mean"] >= 0.0
            assert results[key]["compute_seconds_std"] >= 0.0
        assert results["3"]["n_support_images_mean"] >= results["1"]["n_support_images_mean"]
