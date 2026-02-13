"""
Stratify — Digital PDF Parser
====================================
Native text extraction for text-based PDFs using PyPDF.
Preserves page numbers and basic structural metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader

from ..utils.logger import get_logger, timed_stage
from .router import PageContent

logger = get_logger(__name__)


class DigitalPDFParser:
    """
    Extract text directly from text-layer PDFs.

    This is the *fast path* — no OCR overhead.  Each page produces a
    :class:`PageContent` with ``source="digital"``.
    """

    @timed_stage("Digital PDF Parsing")
    def parse(
        self,
        pdf_path: str | Path,
        page_indices: Optional[List[int]] = None,
    ) -> List[PageContent]:
        """
        Extract text from the specified pages (or all pages).

        Parameters
        ----------
        pdf_path : str | Path
            Path to the PDF file.
        page_indices : list[int], optional
            Zero-based indices of pages to parse.  ``None`` → all pages.

        Returns
        -------
        list[PageContent]
            One entry per parsed page.
        """
        reader = PdfReader(str(pdf_path))
        total = len(reader.pages)

        if page_indices is None:
            page_indices = list(range(total))

        pages: list[PageContent] = []

        for idx in page_indices:
            if idx < 0 or idx >= total:
                logger.warning("Page index %d out of range (total=%d), skipping.", idx, total)
                continue

            raw_text = reader.pages[idx].extract_text() or ""

            # ── Basic metadata extraction ──────────────────────
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            word_count = sum(len(ln.split()) for ln in lines)

            pages.append(
                PageContent(
                    page_number=idx + 1,   # 1-indexed for human readability
                    text=raw_text,
                    source="digital",
                    metadata={
                        "line_count": len(lines),
                        "word_count": word_count,
                        "char_count": len(raw_text),
                    },
                )
            )

        logger.info(
            "Parsed %d digital pages from [bold]%s[/bold]",
            len(pages), Path(pdf_path).name,
            extra={"markup": True},
        )
        return pages
