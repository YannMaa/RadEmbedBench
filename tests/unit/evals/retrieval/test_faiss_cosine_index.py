"""Unit tests for radembedbench.evals.retrieval.faiss_cosine_index.

Synthetic in-memory numpy arrays — no real data. Requires faiss-cpu
(the `retrieval` extra).
"""

from __future__ import annotations

import numpy as np


class TestCosineIndex:
    def test_query_returns_expected_shapes(self) -> None:
        from radembedbench.evals.retrieval.faiss_cosine_index import CosineIndex

        rng = np.random.default_rng(0)
        gallery = rng.standard_normal((50, 16)).astype(np.float32)
        gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
        query = rng.standard_normal((5, 16)).astype(np.float32)
        query /= np.linalg.norm(query, axis=1, keepdims=True)

        index = CosineIndex.from_embeddings(gallery)
        distances, indices = index.query(query, k=3)
        assert distances.shape == (5, 3)
        assert indices.shape == (5, 3)
        assert indices.min() >= 0 and indices.max() < len(gallery)

    def test_identical_vector_is_top1_neighbour(self) -> None:
        """A gallery vector queried against itself must be its own top-1 neighbour."""
        from radembedbench.evals.retrieval.faiss_cosine_index import CosineIndex

        rng = np.random.default_rng(1)
        gallery = rng.standard_normal((20, 8)).astype(np.float32)
        gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)

        index = CosineIndex.from_embeddings(gallery)
        distances, indices = index.query(gallery, k=1)
        np.testing.assert_array_equal(indices[:, 0], np.arange(len(gallery)))
        np.testing.assert_allclose(distances[:, 0], 1.0, atol=1e-5)

    def test_save_and_load_round_trip(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        from radembedbench.evals.retrieval.faiss_cosine_index import CosineIndex

        rng = np.random.default_rng(2)
        gallery = rng.standard_normal((10, 4)).astype(np.float32)
        gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)

        index = CosineIndex.from_embeddings(gallery)
        index_path = tmp_path / "index.faiss"
        index.save(index_path)

        loaded = CosineIndex.load(index_path, dim=4)
        query = gallery[:2]
        _, indices = loaded.query(query, k=1)
        np.testing.assert_array_equal(indices[:, 0], [0, 1])
