"""
Stratify — Semantic Chunker
==================================
Layout-aware document chunking that respects section boundaries,
producing overlapping chunks with rich metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from ..config import get_config
from ..utils.logger import get_logger, timed_stage
from ..ingestion.router import DocumentPayload, PageContent

logger = get_logger(__name__)


@dataclass
class Chunk:
    """A semantically coherent text chunk with provenance metadata."""

    chunk_id: int
    text: str
    page_number: int
    section_type: str                  # title | paragraph | table | list | figure_caption
    token_count: int = 0
    metadata: dict = field(default_factory=dict)


class SemanticChunker:
    """
    Layout-aware semantic chunking engine.

    Strategy:
      1. Iterate over layout regions from the layout analyzer.
      2. Respect section boundaries — never merge across titles.
      3. Merge small contiguous regions of the same type.
      4. Split oversized regions with token-level overlap.
    """

    def __init__(self):
        cfg = get_config().chunking
        self.max_tokens = cfg.max_chunk_tokens
        self.overlap = cfg.overlap_tokens
        self.respect_boundaries = cfg.respect_section_boundaries

    @timed_stage("Semantic Chunking")
    def chunk(self, document: DocumentPayload) -> List[Chunk]:
        """
        Chunk an entire document into semantically coherent segments.

        Parameters
        ----------
        document : DocumentPayload
            Parsed document from the ingestion layer.

        Returns
        -------
        list[Chunk]
        """
        chunks: list[Chunk] = []
        chunk_id = 0

        for page in document.pages:
            if page.regions:
                page_chunks, chunk_id = self._chunk_by_regions(page, chunk_id)
            else:
                page_chunks, chunk_id = self._chunk_fixed(page, chunk_id)

            chunks.extend(page_chunks)

        # Filter degenerate chunks
        min_tokens = get_config().chunking.min_chunk_tokens
        before = len(chunks)
        chunks = [c for c in chunks if c.token_count >= min_tokens]

        logger.info(
            "Produced %d chunks from %d pages (%d filtered).",
            len(chunks), len(document.pages), before - len(chunks),
        )
        return chunks

    # ── Layout-aware chunking ─────────────────────────────────

    def _chunk_by_regions(
        self, page: PageContent, start_id: int
    ) -> tuple[list[Chunk], int]:
        """Chunk based on layout regions, merging small blocks."""
        chunks: list[Chunk] = []
        buffer_text = ""
        buffer_type = "paragraph"
        cid = start_id

        for region in page.regions:
            # Title = section boundary → flush buffer
            if region.region_type == "title" and self.respect_boundaries:
                if buffer_text.strip():
                    for c in self._split_oversized(buffer_text, buffer_type, page.page_number, cid):
                        chunks.append(c)
                        cid += 1
                    buffer_text = ""

                # Emit title as its own chunk
                chunks.append(Chunk(
                    chunk_id=cid,
                    text=region.text.strip(),
                    page_number=page.page_number,
                    section_type="title",
                    token_count=len(region.text.split()),
                    metadata={"confidence": region.confidence},
                ))
                cid += 1
                continue

            # Accumulate into buffer
            candidate = (buffer_text + "\n\n" + region.text).strip() if buffer_text else region.text.strip()
            candidate_tokens = len(candidate.split())

            if candidate_tokens <= self.max_tokens:
                buffer_text = candidate
                buffer_type = region.region_type
            else:
                # Flush current buffer
                if buffer_text.strip():
                    for c in self._split_oversized(buffer_text, buffer_type, page.page_number, cid):
                        chunks.append(c)
                        cid += 1
                buffer_text = region.text.strip()
                buffer_type = region.region_type

        # Flush remaining
        if buffer_text.strip():
            for c in self._split_oversized(buffer_text, buffer_type, page.page_number, cid):
                chunks.append(c)
                cid += 1

        return chunks, cid

    # ── Fixed-size fallback ───────────────────────────────────

    def _chunk_fixed(
        self, page: PageContent, start_id: int
    ) -> tuple[list[Chunk], int]:
        """Simple token-window chunking with overlap."""
        words = page.text.split()
        chunks: list[Chunk] = []
        cid = start_id
        i = 0

        while i < len(words):
            window = words[i : i + self.max_tokens]
            text = " ".join(window)
            chunks.append(Chunk(
                chunk_id=cid,
                text=text,
                page_number=page.page_number,
                section_type="paragraph",
                token_count=len(window),
            ))
            cid += 1
            i += self.max_tokens - self.overlap

        return chunks, cid

    # ── Oversized splitting ───────────────────────────────────

    def _split_oversized(
        self, text: str, section_type: str, page_number: int, start_id: int
    ) -> list[Chunk]:
        """Split a text block that exceeds max_tokens into overlapping chunks."""
        words = text.split()
        if len(words) <= self.max_tokens:
            return [Chunk(
                chunk_id=start_id,
                text=text,
                page_number=page_number,
                section_type=section_type,
                token_count=len(words),
            )]

        chunks: list[Chunk] = []
        i = 0
        cid = start_id
        while i < len(words):
            window = words[i : i + self.max_tokens]
            chunks.append(Chunk(
                chunk_id=cid,
                text=" ".join(window),
                page_number=page_number,
                section_type=section_type,
                token_count=len(window),
            ))
            cid += 1
            i += self.max_tokens - self.overlap

        return chunks
