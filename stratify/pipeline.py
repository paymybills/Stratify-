"""
Stratify — Pipeline Orchestrator
========================================
High-performance semantic retrieval pipeline:

  PDF → Route → Parse/OCR → Chunk → Embed → Index → Retrieve → Rerank

LLM generation is optional via pluggable provider interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from .config import load_config, get_config, StratifyConfig
from .utils.logger import get_logger, timed_stage

from .ingestion.router import DocumentRouter, DocumentPayload
from .chunking.semantic_chunker import SemanticChunker, Chunk
from .retrieval.embedder import Embedder
from .retrieval.vector_store import FAISSVectorStore
from .retrieval.dense_retriever import DenseRetriever
from .retrieval.reranker import CrossEncoderReranker
from .answer.extractor import RetrievalResult, PassageHit
from .providers import LLMProvider, get_provider
from .feedback.evaluator import FeedbackLogger

logger = get_logger(__name__)


class StratifyPipeline:
    """
    High-performance semantic retrieval pipeline.

    Stages:
      1. **Ingest** — route PDF through digital or OCR pathway
      2. **Chunk**  — layout-aware semantic segmentation
      3. **Index**  — embed chunks and build FAISS vector store
      4. **Retrieve** — dense retrieval → cross-encoder reranking
      5. **Generate** (optional) — LLM synthesis via pluggable provider

    All sub-modules are **lazy-loaded** to minimize startup time.
    """

    def __init__(self, config_path: str = "config.yaml"):
        load_config(config_path)
        self.cfg: StratifyConfig = get_config()

        # ── Lazy-initialized components ────────────────────────
        self._router: Optional[DocumentRouter] = None
        self._chunker: Optional[SemanticChunker] = None
        self._embedder: Optional[Embedder] = None
        self._store: Optional[FAISSVectorStore] = None
        self._retriever: Optional[DenseRetriever] = None
        self._reranker: Optional[CrossEncoderReranker] = None
        self._provider: Optional[LLMProvider] = None
        self._provider_loaded: bool = False
        self._feedback: Optional[FeedbackLogger] = None

        # ── State ──────────────────────────────────────────────
        self._document: Optional[DocumentPayload] = None
        self._chunks: Optional[List[Chunk]] = None
        self._indexed: bool = False

    # ── Component accessors (lazy init) ───────────────────────

    @property
    def router(self) -> DocumentRouter:
        if self._router is None:
            self._router = DocumentRouter()
        return self._router

    @property
    def chunker(self) -> SemanticChunker:
        if self._chunker is None:
            self._chunker = SemanticChunker()
        return self._chunker

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    @property
    def store(self) -> FAISSVectorStore:
        if self._store is None:
            self._store = FAISSVectorStore()
        return self._store

    @property
    def retriever(self) -> DenseRetriever:
        if self._retriever is None:
            self._retriever = DenseRetriever(self.embedder, self.store)
        return self._retriever

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        return self._reranker

    @property
    def provider(self) -> Optional[LLMProvider]:
        if not self._provider_loaded:
            self._provider = get_provider(self.cfg)
            self._provider_loaded = True
        return self._provider

    @property
    def feedback_logger(self) -> FeedbackLogger:
        if self._feedback is None:
            self._feedback = FeedbackLogger()
        return self._feedback

    # ── Ingestion + Indexing ──────────────────────────────────

    @timed_stage("Document Ingestion & Indexing")
    def ingest(self, pdf_path: str | Path) -> dict:
        """
        Ingest a PDF: parse → chunk → embed → index.

        Returns ingestion summary dict.
        """
        pdf_path = Path(pdf_path)
        logger.info("=" * 60)
        logger.info("  INGESTING: %s", pdf_path.name)
        logger.info("=" * 60)

        # 1. Route & parse
        self._document = self.router.route(pdf_path)

        # 2. Chunk
        self._chunks = self.chunker.chunk(self._document)

        if not self._chunks:
            logger.warning("No chunks produced — document may be empty.")
            return {"status": "empty", "total_chunks": 0}

        # 3. Embed
        texts = [c.text for c in self._chunks]
        embeddings = self.embedder.encode(texts, show_progress=True)

        # 4. Index
        self.store.add(embeddings, self._chunks)
        self._indexed = True

        summary = {
            "status": "indexed",
            "source_file": pdf_path.name,
            "total_pages": len(self._document.pages),
            "total_chunks": len(self._chunks),
            "index_size": self.store.size,
            "doc_type": self._document.doc_type,
        }

        logger.info(
            "Ingestion complete: %d pages -> %d chunks -> %d vectors",
            summary["total_pages"], summary["total_chunks"], summary["index_size"],
        )
        return summary

    # ── Retrieve ──────────────────────────────────────────────

    @timed_stage("Semantic Retrieval")
    def retrieve(self, query: str) -> RetrievalResult:
        """
        Retrieve and rerank passages for a query.

        Returns calibrated retrieval results with [0,1] scores.
        """
        if not self._indexed:
            raise RuntimeError("No document indexed. Call `ingest(pdf_path)` first.")

        logger.info("-" * 60)
        logger.info("  RETRIEVE: %s", query)
        logger.info("-" * 60)

        # 1. Dense retrieval
        dense_results = self.retriever.retrieve(query)

        # 2. Rerank (optional — skip for speed)
        if self.cfg.retrieval.enable_reranker:
            ranked = self.reranker.rerank(query, dense_results)
        else:
            # Pure FAISS — just take top-N
            top_n = self.cfg.retrieval.top_n_rerank
            min_t = self.cfg.retrieval.min_score_threshold
            ranked = [
                (meta, score)
                for meta, score in dense_results[:top_n]
                if score >= min_t
            ]

        # 3. Build result
        passages = [
            PassageHit(
                text=chunk_meta["text"],
                score=score,
                page_number=chunk_meta.get("page_number", -1),
                section_type=chunk_meta.get("section_type", "unknown"),
                chunk_id=chunk_meta.get("chunk_id", 0),
                token_count=chunk_meta.get("token_count", 0),
            )
            for chunk_meta, score in ranked
        ]

        result = RetrievalResult(
            query=query,
            passages=passages,
            total_candidates=len(dense_results),
            index_size=self.store.size,
            status="ok" if passages else "no_results",
        )

        # 4. Log
        self.feedback_logger.log(result)

        logger.info(
            "Retrieved %d passages (top=%.4f) from %d candidates.",
            len(passages), result.top_score, len(dense_results),
        )
        return result

    # ── Generate (optional) ───────────────────────────────────

    def generate(self, query: str) -> dict:
        """
        Retrieve passages and optionally generate a response via LLM provider.

        Returns both retrieval results and generated text (if provider configured).
        """
        result = self.retrieve(query)
        output = result.to_dict()

        if self.provider and result.passages:
            try:
                passage_dicts = [
                    {"text": p.text, "score": p.score,
                     "page_number": p.page_number, "section_type": p.section_type}
                    for p in result.passages
                ]
                generated = self.provider.generate(query, passage_dicts)
                output["generated"] = generated
                output["provider"] = self.provider.model_id()
            except Exception as exc:
                logger.error("LLM generation failed: %s", exc)
                output["generated"] = None
                output["generation_error"] = str(exc)
        else:
            output["generated"] = None

        return output

    # ── Convenience: single-shot ─────────────────────────────

    def run(self, pdf_path: str | Path, question: str) -> dict:
        """End-to-end: ingest a PDF and retrieve in one call."""
        self.ingest(pdf_path)
        return self.generate(question)

    # ── Index persistence ─────────────────────────────────────

    def save_index(self, name: str = "default") -> None:
        """Persist the FAISS index to disk."""
        self.store.save(name)

    def load_index(self, name: str = "default") -> None:
        """Load a previously saved FAISS index."""
        self.store.load(name)
        self._indexed = True

    # ── Status ────────────────────────────────────────────────

    def status(self) -> dict:
        """Return current pipeline status and configuration."""
        return {
            "indexed": self._indexed,
            "index_size": self.store.size if self._indexed else 0,
            "source_file": (self._document.source_file if self._document else None),
            "total_chunks": len(self._chunks) if self._chunks else 0,
            "embedding_model": self.cfg.embedding.model_name,
            "reranker_model": self.cfg.retrieval.reranker_model,
            "provider": self.provider.model_id() if self.provider else "none",
        }
