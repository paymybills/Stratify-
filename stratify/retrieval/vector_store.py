"""
Stratify — FAISS Vector Store
====================================
Manages a FAISS index for dense inner-product similarity search,
with chunk metadata stored alongside.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np

from ..config import get_config
from ..chunking.semantic_chunker import Chunk
from ..utils.logger import get_logger

logger = get_logger(__name__)


class FAISSVectorStore:
    """
    FAISS-backed vector index with metadata side-car.

    Supports:
      - Inner-product (``IndexFlatIP``) similarity
      - Persistent save / load to disk
      - Chunk metadata retrieval by internal ID
    """

    def __init__(self, dim: Optional[int] = None):
        cfg = get_config()
        self.dim = dim or cfg.embedding.embedding_dim
        self.persist_dir = Path(cfg.index.persist_dir)

        # ── Index ──────────────────────────────────────────────
        self.index = faiss.IndexFlatIP(self.dim)

        # ── Metadata side-car ─────────────────────────────────
        self._chunks: list[dict] = []   # chunk metadata keyed by FAISS id

    @property
    def size(self) -> int:
        return self.index.ntotal

    def add(self, embeddings: np.ndarray, chunks: List[Chunk]) -> None:
        """
        Add vectors and their corresponding chunks to the index.

        Parameters
        ----------
        embeddings : np.ndarray
            Shape ``(n, dim)``, float32, **L2-normalized** for IP search.
        chunks : list[Chunk]
            Chunk objects — metadata is stored alongside the index.
        """
        assert len(embeddings) == len(chunks), "Embedding / chunk count mismatch"
        assert embeddings.shape[1] == self.dim, (
            f"Dimension mismatch: expected {self.dim}, got {embeddings.shape[1]}"
        )

        self.index.add(embeddings)
        for chunk in chunks:
            self._chunks.append({
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "page_number": chunk.page_number,
                "section_type": chunk.section_type,
                "token_count": chunk.token_count,
                "metadata": chunk.metadata,
            })

        logger.info("Added %d vectors → index size = %d", len(chunks), self.size)

    def search(
        self, query_vec: np.ndarray, top_k: int = 20
    ) -> List[Tuple[dict, float]]:
        """
        Search the index for the top-k most similar vectors.

        Scores are calibrated to ``[0, 1]`` via min-max normalization.
        """
        if self.size == 0:
            logger.warning("Search on empty index — returning [].")
            return []

        top_k = min(top_k, self.size)
        scores, ids = self.index.search(query_vec, top_k)

        raw_scores = scores[0]
        valid_mask = ids[0] >= 0

        # ── Calibrate to [0, 1] ────────────────────────────────
        valid_scores = raw_scores[valid_mask]
        if len(valid_scores) == 0:
            return []

        s_min, s_max = float(valid_scores.min()), float(valid_scores.max())
        spread = s_max - s_min if s_max > s_min else 1.0

        results = []
        for score, idx in zip(raw_scores, ids[0]):
            if idx < 0:
                continue
            calibrated = (float(score) - s_min) / spread
            results.append((self._chunks[idx], round(calibrated, 4)))

        return results

    # ── Persistence ───────────────────────────────────────────

    def save(self, name: str = "default") -> None:
        """Persist the FAISS index and metadata to disk."""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        index_path = self.persist_dir / f"{name}.faiss"
        meta_path = self.persist_dir / f"{name}.meta.json"

        faiss.write_index(self.index, str(index_path))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self._chunks, f, ensure_ascii=False)

        logger.info("Saved index (%d vectors) → %s", self.size, index_path)

    def load(self, name: str = "default") -> None:
        """Load a previously saved FAISS index and metadata."""
        index_path = self.persist_dir / f"{name}.faiss"
        meta_path = self.persist_dir / f"{name}.meta.json"

        if not index_path.exists():
            raise FileNotFoundError(f"Index file not found: {index_path}")

        self.index = faiss.read_index(str(index_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            self._chunks = json.load(f)

        logger.info("Loaded index (%d vectors) from %s", self.size, index_path)
