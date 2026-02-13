"""
Stratify — Sentence-Transformer Embedder
===============================================
Device-aware batch encoding with L2-normalization,
wrapping the ``sentence-transformers`` library.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from ..config import get_config
from ..utils.logger import get_logger, timed_stage

logger = get_logger(__name__)


class Embedder:
    """
    Encode text passages and queries into dense vectors using a
    pretrained Sentence-Transformer model.

    Features:
      - Automatic device selection (CPU / CUDA)
      - Batch encoding with configurable batch size
      - Optional L2 normalization for inner-product search
    """

    def __init__(self):
        cfg = get_config().embedding
        self.model_name = cfg.model_name
        self.batch_size = cfg.batch_size
        self.normalize = cfg.normalize
        self.dim = cfg.embedding_dim

        # ── Device selection ───────────────────────────────────
        if cfg.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = cfg.device

        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model on first use."""
        if self._model is None:
            logger.info(
                "Loading embedding model [bold]%s[/bold] on %s …",
                self.model_name, self.device,
                extra={"markup": True},
            )
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @timed_stage("Embedding Encoding")
    def encode(
        self,
        texts: List[str],
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode a list of texts into dense vectors.

        Parameters
        ----------
        texts : list[str]
            Input passages or queries.
        show_progress : bool
            Whether to display a progress bar.

        Returns
        -------
        np.ndarray
            Matrix of shape ``(len(texts), embedding_dim)``, float32.
        """
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        logger.info("Encoded %d texts → (%s)", len(texts), embeddings.shape)
        return embeddings.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string (no progress bar, no timing log)."""
        vec = self.model.encode(
            [query],
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        return vec.astype(np.float32)
