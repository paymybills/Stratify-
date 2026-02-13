"""
Stratify — Retrieval Results
====================================
Clean dataclasses for ranked passage retrieval.
No model dependencies — pure data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PassageHit:
    """A single retrieved passage with calibrated scoring."""

    text: str
    score: float                        # calibrated [0, 1]
    page_number: int
    section_type: str                   # title | paragraph | table | list
    chunk_id: int = 0
    token_count: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Aggregated retrieval output for a query."""

    query: str
    passages: List[PassageHit] = field(default_factory=list)
    total_candidates: int = 0           # before reranking
    index_size: int = 0
    status: str = "ok"                  # ok | empty_index | no_results

    @property
    def top_passage(self) -> Optional[PassageHit]:
        return self.passages[0] if self.passages else None

    @property
    def top_score(self) -> float:
        return self.passages[0].score if self.passages else 0.0

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "top_score": round(self.top_score, 4),
            "total_candidates": self.total_candidates,
            "index_size": self.index_size,
            "status": self.status,
            "passages": [
                {
                    "text": p.text,
                    "score": round(p.score, 4),
                    "page_number": p.page_number,
                    "section_type": p.section_type,
                    "chunk_id": p.chunk_id,
                    "token_count": p.token_count,
                }
                for p in self.passages
            ],
        }
