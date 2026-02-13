"""
Stratify — Provider Factory
===================================
Instantiate the configured LLM provider (or None).
"""

from __future__ import annotations

from typing import Optional

from .base import LLMProvider
from ..utils.logger import get_logger

logger = get_logger(__name__)


def get_provider(config) -> Optional[LLMProvider]:
    """
    Build an LLM provider from the pipeline configuration.

    Returns ``None`` if no provider is configured (provider.type == "none").
    This is the expected default — the retrieval engine works without it.
    """
    prov_cfg = config.provider

    if prov_cfg.type == "none":
        logger.info("LLM provider: none (retrieval-only mode)")
        return None

    if prov_cfg.type == "openai":
        from .openai_provider import OpenAIProvider
        logger.info("LLM provider: openai/%s", prov_cfg.model)
        return OpenAIProvider(
            model=prov_cfg.model,
            api_key=prov_cfg.api_key,
            base_url=prov_cfg.base_url,
        )

    if prov_cfg.type == "ollama":
        from .ollama_provider import OllamaProvider
        logger.info("LLM provider: ollama/%s", prov_cfg.model)
        return OllamaProvider(
            model=prov_cfg.model,
            base_url=prov_cfg.base_url or "http://localhost:11434",
        )

    logger.warning("Unknown provider type '%s' — running retrieval-only.", prov_cfg.type)
    return None
