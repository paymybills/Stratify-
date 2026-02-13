"""
Stratify — Configuration
==============================
Pydantic-based typed configuration loaded from ``config.yaml``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional

import yaml
from pydantic import BaseModel, Field


# ── Sub-models ─────────────────────────────────────────────────

class IngestionConfig(BaseModel):
    scanned_char_threshold: int = 20
    ocr_language: str = "eng"
    ocr_psm_mode: int = 3
    supported_formats: List[str] = [".pdf"]


class LayoutConfig(BaseModel):
    model_name: str = "microsoft/dit-base-finetuned-rvlcdip"
    region_types: List[str] = ["title", "paragraph", "table", "list", "figure_caption"]
    use_heuristics: bool = True


class ChunkingConfig(BaseModel):
    strategy: Literal["layout_aware", "fixed", "sentence"] = "layout_aware"
    max_chunk_tokens: int = 512
    overlap_tokens: int = 64
    min_chunk_tokens: int = 20
    respect_section_boundaries: bool = True


class EmbeddingConfig(BaseModel):
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    batch_size: int = 64
    normalize: bool = True
    device: str = "auto"


class IndexConfig(BaseModel):
    type: Literal["flat_ip", "ivf_flat"] = "flat_ip"
    persist_dir: str = "./index_store"


class RetrievalConfig(BaseModel):
    top_k_dense: int = 20
    top_n_rerank: int = 5
    enable_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    min_score_threshold: float = 0.1


class ProviderConfig(BaseModel):
    type: str = "none"                  # none | openai | ollama
    model: str = ""
    api_key: str = ""
    base_url: str = ""


class FeedbackConfig(BaseModel):
    confidence_threshold: float = 0.25
    enable_feedback_logging: bool = True
    feedback_log_path: str = "./logs/feedback.jsonl"
    failure_categories: List[str] = [
        "no_results", "low_relevance", "retrieval_miss"
    ]


class LoggingConfig(BaseModel):
    level: str = "INFO"
    rich_tracebacks: bool = True
    log_file: Optional[str] = "./logs/pipeline.log"


# ── Root config ────────────────────────────────────────────────

class StratifyConfig(BaseModel):
    """Unified typed configuration for the entire pipeline."""

    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    layout: LayoutConfig = Field(default_factory=LayoutConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    feedback: FeedbackConfig = Field(default_factory=FeedbackConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


# ── Singleton loader ──────────────────────────────────────────

_instance: Optional[StratifyConfig] = None


def load_config(path: str | Path = "config.yaml") -> StratifyConfig:
    """Load configuration from YAML, caching the result as a singleton."""
    global _instance
    if _instance is not None:
        return _instance

    config_path = Path(path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        _instance = StratifyConfig(**raw)
    else:
        _instance = StratifyConfig()

    return _instance


def get_config() -> StratifyConfig:
    """Return the cached config, loading defaults if needed."""
    if _instance is None:
        return load_config()
    return _instance
