"""
Stratify — LLM Provider Interface
=========================================
Abstract base for pluggable generation backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class LLMProvider(ABC):
    """
    Abstract LLM provider for optional generation.

    Implementations receive retrieved passages and produce a synthesized
    response.  The retrieval pipeline is provider-agnostic — this layer
    is strictly optional.
    """

    @abstractmethod
    def generate(self, query: str, passages: List[dict]) -> str:
        """
        Generate a response given a query and ranked passages.

        Parameters
        ----------
        query : str
            The user's natural-language query.
        passages : list[dict]
            Ranked passages from the retrieval pipeline, each with
            ``text``, ``score``, ``page_number``, ``section_type``.

        Returns
        -------
        str
            Generated response text.
        """

    @abstractmethod
    def model_id(self) -> str:
        """Return a human-readable model identifier."""

    def health(self) -> bool:
        """Check if the provider backend is reachable."""
        return True
