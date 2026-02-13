"""
Stratify — Ollama Provider
=================================
Local inference via Ollama HTTP API.
"""

from __future__ import annotations

import json
from typing import List

import requests

from .base import LLMProvider


class OllamaProvider(LLMProvider):
    """
    Local Ollama generation provider.

    Communicates with the Ollama HTTP API (default ``http://localhost:11434``).
    No API key required.
    """

    def __init__(self, model: str = "mistral", base_url: str = "http://localhost:11434"):
        self._model = model
        self._base_url = base_url.rstrip("/")

    def generate(self, query: str, passages: List[dict]) -> str:
        context = "\n\n---\n\n".join(
            f"[Page {p['page_number']}, {p['section_type']}] (score: {p['score']:.2f})\n{p['text']}"
            for p in passages
        )

        prompt = (
            "You are a precise document analyst. Answer the question using ONLY "
            "the provided passages. Cite page numbers. If the passages don't "
            "contain the answer, say so.\n\n"
            f"Passages:\n{context}\n\nQuestion: {query}"
        )

        resp = requests.post(
            f"{self._base_url}/api/generate",
            json={"model": self._model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("response", "")

    def model_id(self) -> str:
        return f"ollama/{self._model}"

    def health(self) -> bool:
        try:
            r = requests.get(f"{self._base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except Exception:
            return False
