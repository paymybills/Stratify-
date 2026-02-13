"""
Stratify — Feedback & Evaluation
========================================
Feedback logging and retrieval quality monitoring.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..config import get_config
from ..answer.extractor import RetrievalResult
from ..utils.logger import get_logger

logger = get_logger(__name__)


class FeedbackLogger:
    """
    Persist query → retrieval tuples to a JSONL log.

    Creates a dataset for:
      - Offline retrieval quality analysis
      - Score distribution monitoring
      - Query pattern tracking
    """

    def __init__(self):
        cfg = get_config().feedback
        self.enabled = cfg.enable_feedback_logging
        self.log_path = Path(cfg.feedback_log_path)

        if self.enabled:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        result: RetrievalResult,
        user_feedback: Optional[str] = None,
    ) -> None:
        """Log a retrieval run for analysis."""
        if not self.enabled:
            return

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": result.query,
            "status": result.status,
            "top_score": result.top_score,
            "num_passages": len(result.passages),
            "total_candidates": result.total_candidates,
            "user_feedback": user_feedback,
            "passage_scores": [
                {"score": p.score, "page": p.page_number, "tokens": p.token_count}
                for p in result.passages
            ],
        }

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        logger.debug("Feedback logged -> %s", self.log_path)
