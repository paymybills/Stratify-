"""
Stratify — Document Router
================================
Heuristic-based routing: classifies a PDF as text-native or scanned,
then dispatches to the appropriate ingestion pathway.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal

from pypdf import PdfReader

from ..config import get_config
from ..utils.logger import get_logger, timed_stage

logger = get_logger(__name__)


# ── Shared data structures ─────────────────────────────────────

@dataclass
class PageContent:
    """Normalized representation of a single extracted page."""

    page_number: int
    text: str
    source: Literal["digital", "ocr"]
    regions: List["LayoutRegion"] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class LayoutRegion:
    """A classified region within a page (title, paragraph, table, etc.)."""

    region_type: str          # title | paragraph | table | list | figure_caption
    text: str
    bbox: tuple | None = None  # (x0, y0, x1, y1) if available
    confidence: float = 1.0


@dataclass
class DocumentPayload:
    """Complete parsed document, ready for chunking."""

    source_path: str
    doc_type: Literal["digital", "scanned", "mixed"]
    pages: List[PageContent] = field(default_factory=list)
    total_pages: int = 0
    metadata: dict = field(default_factory=dict)


# ── Router ─────────────────────────────────────────────────────

class DocumentRouter:
    """
    Analyze a PDF and route it through the optimal ingestion path:

    - **Digital path** → direct text extraction (fast, high-fidelity)
    - **Scanned path** → OCR + image-based processing (handles image-only PDFs)
    - **Mixed**       → per-page bifurcation (some pages digital, some scanned)
    """

    def __init__(self):
        self.cfg = get_config().ingestion
        self._char_threshold = self.cfg.scanned_char_threshold

    @timed_stage("Document Routing")
    def route(self, pdf_path: str | Path) -> DocumentPayload:
        """
        Classify the document and dispatch to the correct parser(s).

        Returns a fully-populated ``DocumentPayload``.
        """
        from .digital_parser import DigitalPDFParser
        from .ocr_engine import OCREngine
        from .layout_analyzer import LayoutAnalyzer

        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() not in self.cfg.supported_formats:
            raise ValueError(f"Unsupported format: {pdf_path.suffix}")

        reader = PdfReader(str(pdf_path))
        total = len(reader.pages)

        # ── Per-page classification ────────────────────────────
        digital_pages: list[int] = []
        scanned_pages: list[int] = []

        for i, page in enumerate(reader.pages):
            raw_text = page.extract_text() or ""
            if len(raw_text.strip()) >= self._char_threshold:
                digital_pages.append(i)
            else:
                scanned_pages.append(i)

        # ── Determine document type ───────────────────────────
        if not scanned_pages:
            doc_type = "digital"
        elif not digital_pages:
            doc_type = "scanned"
        else:
            doc_type = "mixed"

        logger.info(
            "Routed [bold]%s[/bold]  →  type=%s  (digital=%d, scanned=%d, total=%d)",
            pdf_path.name, doc_type, len(digital_pages), len(scanned_pages), total,
            extra={"markup": True},
        )

        # ── Parse pages ───────────────────────────────────────
        digital_parser = DigitalPDFParser()
        ocr_engine = OCREngine()
        layout_analyzer = LayoutAnalyzer()

        pages: list[PageContent] = []

        if digital_pages:
            pages.extend(digital_parser.parse(pdf_path, page_indices=digital_pages))
        if scanned_pages:
            pages.extend(ocr_engine.process(pdf_path, page_indices=scanned_pages))

        # Sort pages back into order
        pages.sort(key=lambda p: p.page_number)

        # ── Layout analysis ───────────────────────────────────
        for page in pages:
            page.regions = layout_analyzer.analyze(page)

        return DocumentPayload(
            source_path=str(pdf_path),
            doc_type=doc_type,
            pages=pages,
            total_pages=total,
            metadata={
                "digital_pages": digital_pages,
                "scanned_pages": scanned_pages,
            },
        )
