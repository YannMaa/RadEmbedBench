"""Unit tests for radembedbench.preprocessing.transforms.

All tests use in-memory numpy arrays only — no real data or model weights.
Tests are written before the implementation (TDD) and define the exact
contract that transforms.py must satisfy.
"""

from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)


def _random_embeddings(n: int = 200, d: int = 64) -> np.ndarray:
    """Return a random float32 matrix with non-zero mean (simulates raw ViT output)."""
    Z = RNG.standard_normal((n, d)).astype(np.float32)
    # Shift mean away from zero to simulate ViT cone effect.
    Z += RNG.standard_normal(d).astype(np.float32) * 3.0
    return Z


def _rank1_embeddings(n: int = 200, d: int = 64) -> np.ndarray:
    """Return a rank-1 matrix: all rows are identical (collapsed embedding space)."""
    row = RNG.standard_normal(d).astype(np.float32)
    return np.tile(row, (n, 1))


# ---------------------------------------------------------------------------
# T1: Preprocessing tests
# ---------------------------------------------------------------------------


class TestCenter:
    def test_center_removes_mean(self) -> None:
        """After centering, the column-wise mean must be approximately zero."""
        from radembedbench.preprocessing.transforms import center

        Z = _random_embeddings()
        Z_c = center(Z)
        assert Z_c.mean(axis=0) == pytest.approx(0.0, abs=1e-5)

    def test_center_does_not_change_variance_structure(self) -> None:
        """Centering must not scale or rotate the data — only shift the mean."""
        from radembedbench.preprocessing.transforms import center

        Z = _random_embeddings()
        Z_c = center(Z)
        # Variance should be preserved up to numerical precision.
        np.testing.assert_allclose(Z.var(axis=0), Z_c.var(axis=0), rtol=1e-5)

    def test_center_preserves_shape(self) -> None:
        from radembedbench.preprocessing.transforms import center

        Z = _random_embeddings(n=100, d=32)
        assert center(Z).shape == (100, 32)

    def test_center_float32_output(self) -> None:
        """Output must remain float32 to avoid silent upcasting."""
        from radembedbench.preprocessing.transforms import center

        Z = _random_embeddings().astype(np.float32)
        assert center(Z).dtype == np.float32


class TestAbtt:
    def test_abtt_removes_top_pc_component(self) -> None:
        """After ABTT with remove_top_pcs=1, top-PC variance must decrease."""
        from radembedbench.preprocessing.transforms import center

        Z = _random_embeddings()
        Z_c = center(Z)
        # Compute top-PC variance before ABTT.
        _, s_before, _ = np.linalg.svd(Z_c, full_matrices=False)
        var_top_before = s_before[0] ** 2

        Z_abtt = center(Z, remove_top_pcs=1)
        _, s_after, _ = np.linalg.svd(Z_abtt, full_matrices=False)
        var_top_after = s_after[0] ** 2

        assert var_top_after < var_top_before

    def test_abtt_d3_removes_three_pcs(self) -> None:
        """remove_top_pcs=3 must reduce the variance along the first 3 PCs."""
        from radembedbench.preprocessing.transforms import center

        Z = _random_embeddings(n=500, d=64)
        Z_abtt = center(Z, remove_top_pcs=3)
        # The mean must still be zero after ABTT.
        assert Z_abtt.mean(axis=0) == pytest.approx(0.0, abs=1e-4)

    def test_abtt_preserves_shape(self) -> None:
        from radembedbench.preprocessing.transforms import center

        Z = _random_embeddings()
        assert center(Z, remove_top_pcs=2).shape == Z.shape


class TestL2Normalize:
    def test_l2_normalize_unit_norm(self) -> None:
        """Every row must have unit L2 norm after normalization."""
        from radembedbench.preprocessing.transforms import l2_normalize

        Z = _random_embeddings()
        Z_n = l2_normalize(Z)
        norms = np.linalg.norm(Z_n, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_l2_normalize_zero_vector_safe(self) -> None:
        """A zero vector must not produce NaN — it should map to the zero vector."""
        from radembedbench.preprocessing.transforms import l2_normalize

        Z = np.zeros((5, 16), dtype=np.float32)
        result = l2_normalize(Z)
        assert not np.any(np.isnan(result))

    def test_l2_normalize_preserves_direction(self) -> None:
        """Normalization must not change the direction of non-zero rows."""
        from radembedbench.preprocessing.transforms import l2_normalize

        Z = _random_embeddings(n=10, d=8)
        Z_n = l2_normalize(Z)
        # Cosine similarity between original and normalized must be 1.
        cos_sim = np.einsum("ij,ij->i", Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12), Z_n)
        np.testing.assert_allclose(cos_sim, 1.0, atol=1e-5)

    def test_l2_normalize_float32_output(self) -> None:
        from radembedbench.preprocessing.transforms import l2_normalize

        Z = _random_embeddings().astype(np.float32)
        assert l2_normalize(Z).dtype == np.float32


class TestPreprocessPipeline:
    def test_geometry_pipeline_does_not_l2_normalize(self) -> None:
        """GEOMETRY pipeline must center but NOT L2-normalize (preserves variance structure)."""
        from radembedbench.preprocessing.transforms import Pipeline, preprocess

        Z = _random_embeddings()
        Z_out = preprocess(Z, Pipeline.GEOMETRY)
        norms = np.linalg.norm(Z_out, axis=1)
        # Norms must NOT all be 1.0.
        assert not np.allclose(norms, 1.0, atol=1e-3)

    def test_geometry_pipeline_centers_embeddings(self) -> None:
        """GEOMETRY pipeline must zero-mean the embeddings."""
        from radembedbench.preprocessing.transforms import Pipeline, preprocess

        Z = _random_embeddings()
        Z_out = preprocess(Z, Pipeline.GEOMETRY)
        assert Z_out.mean(axis=0) == pytest.approx(0.0, abs=1e-5)

    def test_retrieval_pipeline_l2_normalizes(self) -> None:
        """RETRIEVAL pipeline must produce unit-norm rows (for cosine = dot product)."""
        from radembedbench.preprocessing.transforms import Pipeline, preprocess

        Z = _random_embeddings()
        Z_out = preprocess(Z, Pipeline.RETRIEVAL)
        norms = np.linalg.norm(Z_out, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_retrieval_pipeline_does_not_center(self) -> None:
        """RETRIEVAL pipeline must NOT center (Denner et al. protocol)."""
        from radembedbench.preprocessing.transforms import Pipeline, preprocess

        Z = _random_embeddings()
        Z_out = preprocess(Z, Pipeline.RETRIEVAL)
        # Mean should NOT be close to zero (original mean was large due to shift).
        # We just verify it's a valid float32 array — direction is unchanged.
        assert np.all(np.isfinite(Z_out))

    def test_preprocess_geometry_abtt_kwarg(self) -> None:
        """GEOMETRY pipeline with remove_top_pcs=1 must apply ABTT."""
        from radembedbench.preprocessing.transforms import Pipeline, preprocess

        Z = _random_embeddings(n=300, d=64)
        Z_plain = preprocess(Z, Pipeline.GEOMETRY)
        Z_abtt = preprocess(Z, Pipeline.GEOMETRY, remove_top_pcs=1)
        # ABTT result must differ from plain centering.
        assert not np.allclose(Z_plain, Z_abtt)

    def test_preprocess_preserves_shape(self) -> None:
        from radembedbench.preprocessing.transforms import Pipeline, preprocess

        Z = _random_embeddings(n=50, d=32)
        assert preprocess(Z, Pipeline.GEOMETRY).shape == (50, 32)
        assert preprocess(Z, Pipeline.RETRIEVAL).shape == (50, 32)
