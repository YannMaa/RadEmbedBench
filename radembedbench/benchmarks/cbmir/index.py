"""FAISS-based cosine similarity index for CBMIR retrieval.

Builds an IndexFlatIP over L2-normalized gallery embeddings so that the inner
product equals cosine similarity (no approximation — exact search).

Reference: Denner et al. 2025 (Section 3.2 — Retrieval Setup).
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class CosineIndex:
    """Exact cosine similarity index using FAISS IndexFlatIP.

    Gallery embeddings must be L2-normalized before indexing so that inner
    product equals cosine similarity. This mirrors the Denner et al. pipeline.
    """

    def __init__(self, dim: int) -> None:
        # IndexFlatIP uses inner product — equivalent to cosine for unit-norm vectors.
        self._index = faiss.IndexFlatIP(dim)
        self._dim = dim

    @classmethod
    def from_embeddings(cls, gallery_embeddings: np.ndarray) -> CosineIndex:
        """Build an index from a pre-L2-normalized gallery.

        Args:
            gallery_embeddings: (N_gallery, D) float32, already L2-normalized.

        Returns:
            Populated CosineIndex ready for querying.
        """
        gallery_embeddings = np.asarray(gallery_embeddings, dtype=np.float32)
        idx = cls(gallery_embeddings.shape[1])
        # FAISS requires C-contiguous float32.
        idx._index.add(np.ascontiguousarray(gallery_embeddings))
        return idx

    def query(self, query_embeddings: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Find the k nearest gallery vectors for each query.

        Args:
            query_embeddings: (N_query, D) float32, already L2-normalized.
            k: Number of nearest neighbours to retrieve per query.

        Returns:
            Tuple of (distances, indices), each shape (N_query, k).
            Distances are cosine similarities in [-1, 1] (higher = more similar).
            Indices are gallery row indices.
        """
        query_embeddings = np.ascontiguousarray(query_embeddings, dtype=np.float32)
        distances, indices = self._index.search(query_embeddings, k)
        return distances, indices

    def save(self, path: Path | str) -> None:
        """Persist the FAISS index to disk for later reuse."""
        faiss.write_index(self._index, str(path))

    @classmethod
    def load(cls, path: Path | str, dim: int) -> CosineIndex:
        """Load a previously saved FAISS index from disk."""
        idx = cls(dim)
        idx._index = faiss.read_index(str(path))
        return idx
