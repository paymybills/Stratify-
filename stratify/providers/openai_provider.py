"""
Stratify — OpenAI-Compatible Provider
=============================================
Works with OpenAI, Azure OpenAI, or any OpenAI-compatible endpoint.
"""

from __future__ import annotations

from typing import List

from .base import LLMProvider


class OpenAIProvider(LLMProvider):
    """
    OpenAI-compatible generation provider.

    Requires ``openai`` package and an API key (via config or env var).
    """

    def __init__(self, model: str = "gpt-4o-mini", api_key: str = "", base_url: str = ""):
        self._model = model
        self._api_key = api_key
        self._base_url = base_url or None
        self._client = None

    def _get_client(self):
        if self._client is None:
            import openai
            kwargs = {"api_key": self._api_key} if self._api_key else {}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = openai.OpenAI(**kwargs)
        return self._client

    def generate(self, query: str, passages: List[dict]) -> str:
        context = "\n\n---\n\n".join(
            f"[Page {p['page_number']}, {p['section_type']}] (score: {p['score']:.2f})\n{p['text']}"
            for p in passages
        )

        response = self._get_client().chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise document analyst. Answer the user's question "
                        "using ONLY the provided passages. Cite page numbers. "
                        "If the passages don't contain the answer, say so."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Passages:\n{context}\n\nQuestion: {query}",
                },
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    def model_id(self) -> str:
        return f"openai/{self._model}"

    def health(self) -> bool:
        try:
            self._get_client().models.list()
            return True
        except Exception:
            return False
