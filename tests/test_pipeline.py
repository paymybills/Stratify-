"""
stratify — Pipeline Smoke Tests
=======================================
Unit and integration tests for the core pipeline components.
"""

import json
import tempfile
from pathlib import Path

import pytest


# ── Unit: Layout Analyzer ─────────────────────────────────────

class TestLayoutAnalyzer:
    """Test the heuristic layout analyzer."""

    def test_classify_title_allcaps(self):
        from stratify.ingestion.layout_analyzer import LayoutAnalyzer

        analyzer = LayoutAnalyzer()
        block = "INTRODUCTION"
        result = analyzer._classify_block(block)
        assert result == "title"

    def test_classify_numbered_title(self):
        from stratify.ingestion.layout_analyzer import LayoutAnalyzer

        analyzer = LayoutAnalyzer()
        block = "1.2 Background and Motivation"
        result = analyzer._classify_block(block)
        assert result == "title"

    def test_classify_paragraph(self):
        from stratify.ingestion.layout_analyzer import LayoutAnalyzer

        analyzer = LayoutAnalyzer()
        block = (
            "This is a normal paragraph that discusses the methodology "
            "used in the study. It contains multiple sentences and extends "
            "over several lines of text."
        )
        result = analyzer._classify_block(block)
        assert result == "paragraph"

    def test_classify_list(self):
        from stratify.ingestion.layout_analyzer import LayoutAnalyzer

        analyzer = LayoutAnalyzer()
        block = "- Item one\n- Item two\n- Item three\n- Item four"
        result = analyzer._classify_block(block)
        assert result == "list"

    def test_classify_figure_caption(self):
        from stratify.ingestion.layout_analyzer import LayoutAnalyzer

        analyzer = LayoutAnalyzer()
        block = "Figure 1. Distribution of answer confidence scores."
        result = analyzer._classify_block(block)
        assert result == "figure_caption"


# ── Unit: Semantic Chunker ────────────────────────────────────

class TestSemanticChunker:
    """Test the semantic chunker's splitting logic."""

    def test_fixed_chunking_produces_chunks(self):
        from stratify.chunking.semantic_chunker import SemanticChunker
        from stratify.ingestion.router import PageContent

        chunker = SemanticChunker()
        page = PageContent(
            page_number=1,
            text=" ".join([f"word{i}" for i in range(500)]),
            source="digital",
        )
        chunks, _ = chunker._chunk_fixed(page, start_id=0)
        assert len(chunks) > 1, "500 words should produce multiple chunks"
        assert all(c.token_count <= chunker.max_tokens for c in chunks)

    def test_oversized_split_respects_overlap(self):
        from stratify.chunking.semantic_chunker import SemanticChunker

        chunker = SemanticChunker()
        text = " ".join([f"w{i}" for i in range(400)])
        chunks = chunker._split_oversized(text, "paragraph", 1, 0)
        assert len(chunks) >= 2
        # Verify overlap exists by checking that chunks are not edge-to-edge
        total_tokens = sum(c.token_count for c in chunks)
        assert total_tokens > 400  # overlap means total > original


# ── Unit: Config ──────────────────────────────────────────────

class TestConfig:
    """Test config loading."""

    def test_default_config_loads(self):
        from stratify.config import stratifyConfig

        cfg = stratifyConfig()
        assert cfg.embedding.embedding_dim == 384
        assert cfg.retrieval.top_k_dense == 20
        assert cfg.feedback.confidence_threshold == 0.35

    def test_yaml_config_loads(self):
        from stratify.config import stratifyConfig

        import yaml

        raw = {
            "embedding": {"embedding_dim": 768},
            "retrieval": {"top_k_dense": 50},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.dump(raw, f)
            tmp_path = f.name

        with open(tmp_path) as f:
            data = yaml.safe_load(f)
        cfg = stratifyConfig(**data)
        assert cfg.embedding.embedding_dim == 768
        assert cfg.retrieval.top_k_dense == 50

        Path(tmp_path).unlink()


# ── Unit: FAISS Vector Store ─────────────────────────────────

class TestVectorStore:
    """Test FAISS vector store add/search."""

    def test_add_and_search(self):
        import numpy as np
        from stratify.retrieval.vector_store import FAISSVectorStore
        from stratify.chunking.semantic_chunker import Chunk

        store = FAISSVectorStore(dim=4)

        chunks = [
            Chunk(chunk_id=0, text="hello world", page_number=1, section_type="paragraph", token_count=2),
            Chunk(chunk_id=1, text="foo bar baz", page_number=1, section_type="paragraph", token_count=3),
        ]

        # Random embeddings (normalized for IP)
        vecs = np.random.randn(2, 4).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / norms

        store.add(vecs, chunks)
        assert store.size == 2

        query = vecs[:1]  # search with first vector
        results = store.search(query, top_k=2)
        assert len(results) == 2
        assert results[0][0]["text"] == "hello world"  # should match itself best


# ── Integration: Import check ────────────────────────────────

class TestImports:
    """Ensure all modules import cleanly."""

    def test_import_pipeline(self):
        from stratify.pipeline import stratifyPipeline
        assert stratifyPipeline is not None

    def test_import_ingestion(self):
        from stratify.ingestion import DocumentRouter, DigitalPDFParser, OCREngine, LayoutAnalyzer
        assert all([DocumentRouter, DigitalPDFParser, OCREngine, LayoutAnalyzer])

    def test_import_chunking(self):
        from stratify.chunking import SemanticChunker
        assert SemanticChunker is not None

    def test_import_retrieval(self):
        from stratify.retrieval import Embedder, FAISSVectorStore, DenseRetriever, CrossEncoderReranker
        assert all([Embedder, FAISSVectorStore, DenseRetriever, CrossEncoderReranker])

    def test_import_answer(self):
        from stratify.answer import AnswerExtractor
        assert AnswerExtractor is not None

    def test_import_feedback(self):
        from stratify.feedback import ConfidenceCalibrator, FailureTaxonomy, FeedbackLogger
        assert all([ConfidenceCalibrator, FailureTaxonomy, FeedbackLogger])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
