"""
Stratify — Dense Retriever
=================================
Top-k dense retrieval: encodes the query and searches the FAISS index.
"""

from __future__ import annotations

from typing import List, Tuple

from ..config import get_config
from ..utils.logger import get_logger, timed_stage
from .embedder import Embedder
from .vector_store import FAISSVectorStore

logger = get_logger(__name__)


class DenseRetriever:
    """
    First-stage retriever using dense embeddings + FAISS.

    1. Encode the user query via the shared :class:`Embedder`.
    2. Perform approximate nearest-neighbour search in the FAISS index.
    3. Return top-k candidate passages with similarity scores.
    """

    def __init__(self, embedder: Embedder, store: FAISSVectorStore):
        self.embedder = embedder
        self.store = store
        self.top_k = get_config().retrieval.top_k_dense

    @timed_stage("Dense Retrieval")
    def retrieve(self, query: str) -> List[Tuple[dict, float]]:
        """
        Retrieve the most relevant chunks for a given query.

        Parameters
        ----------
        query : str
            Natural-language question.

        Returns
        -------
        list[tuple[dict, float]]
            ``(chunk_metadata, similarity_score)`` pairs, descending.
        """
        query_vec = self.embedder.encode_query(query)
        results = self.store.search(query_vec, top_k=self.top_k)
        logger.info("Dense retrieval returned %d candidates.", len(results))
        return results
