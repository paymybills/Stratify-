"""
Stratify — Cross-Encoder Reranker
========================================
Second-stage reranking using a cross-encoder model that jointly
scores (query, passage) pairs for fine-grained relevance.
"""

from __future__ import annotations

from typing import List, Tuple

from sentence_transformers import CrossEncoder

from ..config import get_config
from ..utils.logger import get_logger, timed_stage

logger = get_logger(__name__)


class CrossEncoderReranker:
    """
    Cross-encoder reranker for the retrieval pipeline.

    After dense retrieval returns coarse top-k, the reranker:
      1. Forms ``(query, passage_text)`` pairs
      2. Scores each pair with a cross-encoder (interaction-based)
      3. Re-sorts by relevance and returns top-n

    This is significantly more accurate than bi-encoder similarity
    but too expensive to run over the full corpus — hence the two-stage
    design.
    """

    def __init__(self):
        cfg = get_config().retrieval
        self.model_name = cfg.reranker_model
        self.top_n = cfg.top_n_rerank
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        """Lazy-load the cross-encoder on first use."""
        if self._model is None:
            logger.info(
                "Loading reranker [bold]%s[/bold] …",
                self.model_name,
                extra={"markup": True},
            )
            self._model = CrossEncoder(self.model_name)
        return self._model

    @timed_stage("Cross-Encoder Reranking")
    def rerank(
        self,
        query: str,
        candidates: List[Tuple[dict, float]],
    ) -> List[Tuple[dict, float]]:
        """
        Rerank candidate passages using the cross-encoder.

        Scores are calibrated to ``[0, 1]`` via sigmoid normalization.
        """
        if not candidates:
            return []

        # ── Form pairs ────────────────────────────────────────
        pairs = [(query, cand["text"]) for cand, _ in candidates]

        # ── Score ─────────────────────────────────────────────
        raw_scores = self.model.predict(pairs)

        import math
        scored = [
            (meta, round(1.0 / (1.0 + math.exp(-float(s))), 4))
            for (meta, _), s in zip(candidates, raw_scores)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        # ── Filter by threshold ───────────────────────────────
        min_t = get_config().retrieval.min_score_threshold
        top = [(m, s) for m, s in scored[:self.top_n] if s >= min_t]

        logger.info(
            "Reranked %d → %d candidates (top score=%.4f).",
            len(candidates), len(top), top[0][1] if top else 0,
        )
        return top
