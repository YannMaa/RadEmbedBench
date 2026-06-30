"""Canonical embedding preprocessing transforms.

Preprocessing order matters: applying steps in the wrong sequence invalidates
metric semantics (see RESEARCH_BRIEF.md §Preprocessing Specification).

Two named pipelines enforce correct ordering:

GEOMETRY pipeline  (for RankMe, IsoScore, hubness, linear probe, class separation):
    center(Z, remove_top_pcs=D)   →   raw centered (+ optional ABTT)
    NOTE: do NOT L2-normalize before these metrics — variance structure required.

RETRIEVAL pipeline  (for FAISS cosine index, P@k — Denner et al. protocol):
    l2_normalize(Z)               →   unit-sphere projection
    NOTE: Denner et al. do NOT center before retrieval; this is intentional.

References:
    - Rudman et al. 2022 (IsoScore) — centering required to remove ViT cone effect.
    - Mu & Viswanath 2018 (ABTT) — All-But-The-Top removes dominant PC directions.
    - Denner et al. 2025 (CBMIR) — retrieval index uses plain L2 norm, no centering.
"""

from __future__ import annotations

from enum import Enum, auto

import numpy as np


class Pipeline(Enum):
    """Named preprocessing pipelines that enforce correct operation ordering."""

    GEOMETRY = auto()   # center (+ ABTT) — for geometry metrics
    RETRIEVAL = auto()  # L2 normalize — for FAISS cosine index


def center(Z: np.ndarray, *, remove_top_pcs: int = 0) -> np.ndarray:
    """Subtract the column-wise mean and optionally project out top principal components.

    Args:
        Z: Raw embedding matrix of shape (N, D), float32.
        remove_top_pcs: Number of top PCs to remove after centering (ABTT).
            0 = plain centering only; 1 or 3 for standard ABTT ablation.
            Do NOT apply before RankMe — ABTT changes the SVD spectrum.

    Returns:
        Centered (and optionally ABTT-projected) embedding matrix, same shape and dtype.
    """
    Z = np.asarray(Z, dtype=np.float32)
    Z_c = Z - Z.mean(axis=0, keepdims=True)

    if remove_top_pcs > 0:
        Z_c = _remove_top_pcs(Z_c, remove_top_pcs)

    return Z_c


def _remove_top_pcs(Z: np.ndarray, n_pcs: int) -> np.ndarray:
    """Project out the top-n principal component directions (ABTT).

    Uses thin SVD so memory cost is O(N·D) not O(N²).

    Args:
        Z: Zero-mean embedding matrix (N, D), float32.
        n_pcs: Number of top principal component directions to remove.

    Returns:
        Projected matrix with same shape and dtype as Z.
    """
    # Limit n_pcs to available rank.
    n_pcs = min(n_pcs, min(Z.shape) - 1)
    if n_pcs <= 0:
        return Z

    # Compute the top-n_pcs principal components via thin SVD.
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    top_pcs = Vt[:n_pcs]  # shape (n_pcs, D)

    # Subtract the projection onto the top PC subspace.
    projections = Z @ top_pcs.T @ top_pcs  # shape (N, D)
    return (Z - projections).astype(np.float32)


def l2_normalize(Z: np.ndarray) -> np.ndarray:
    """Divide each row by its L2 norm, projecting onto the unit hypersphere S^{d-1}.

    Zero vectors are left as zero (no NaN).

    Args:
        Z: Embedding matrix of shape (N, D), any float dtype.

    Returns:
        Unit-norm matrix of shape (N, D), float32.
    """
    Z = np.asarray(Z, dtype=np.float32)
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    # Avoid division by zero for zero vectors — they remain zero.
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (Z / norms).astype(np.float32)


def preprocess(
    Z: np.ndarray,
    pipeline: Pipeline,
    *,
    remove_top_pcs: int = 0,
) -> np.ndarray:
    """Apply the canonical preprocessing pipeline to a raw embedding matrix.

    Args:
        Z: Raw embedding matrix (N, D), float32.
        pipeline: Which pipeline to apply (GEOMETRY or RETRIEVAL).
        remove_top_pcs: Only used with Pipeline.GEOMETRY. Number of top PCs
            to remove after centering (ABTT ablation). 0 = plain centering.

    Returns:
        Preprocessed embedding matrix, float32.

    Raises:
        ValueError: If an unknown pipeline value is passed.
    """
    Z = np.asarray(Z, dtype=np.float32)

    if pipeline is Pipeline.GEOMETRY:
        # Center first (required for all geometry metrics).
        # ABTT is applied if remove_top_pcs > 0.
        return center(Z, remove_top_pcs=remove_top_pcs)

    if pipeline is Pipeline.RETRIEVAL:
        # Denner et al. protocol: plain L2 normalization, no centering.
        # Cosine similarity = inner product on the unit sphere.
        return l2_normalize(Z)

    raise ValueError(f"Unknown pipeline: {pipeline!r}. Use Pipeline.GEOMETRY or Pipeline.RETRIEVAL.")
