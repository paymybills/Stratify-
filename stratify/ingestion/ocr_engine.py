"""
Stratify — OCR Engine
===========================
Tesseract-based OCR for scanned / image-only PDF pages.
Converts pages to images via pdf2image, then runs OCR.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from ..config import get_config
from ..utils.logger import get_logger, timed_stage
from .router import PageContent

logger = get_logger(__name__)


class OCREngine:
    """
    Process scanned PDF pages through Tesseract OCR.

    Pipeline:  PDF page → raster image (pdf2image) → Tesseract → text.
    """

    def __init__(self):
        cfg = get_config().ingestion
        self.language = cfg.ocr_language
        self.psm_mode = cfg.ocr_psm_mode

    @timed_stage("OCR Processing")
    def process(
        self,
        pdf_path: str | Path,
        page_indices: Optional[List[int]] = None,
    ) -> List[PageContent]:
        """
        Run OCR on the specified pages of a PDF.

        Parameters
        ----------
        pdf_path : str | Path
            Path to the PDF file.
        page_indices : list[int], optional
            Zero-based page indices to OCR.

        Returns
        -------
        list[PageContent]
        """
        try:
            from pdf2image import convert_from_path
            import pytesseract
        except ImportError as exc:
            logger.error(
                "OCR dependencies missing (%s). "
                "Install with: pip install pytesseract pdf2image",
                exc,
            )
            raise

        pdf_path = Path(pdf_path)
        pages: list[PageContent] = []

        # Convert requested pages to images
        # pdf2image uses 1-indexed pages
        if page_indices is not None:
            first_page = min(page_indices) + 1
            last_page = max(page_indices) + 1
        else:
            first_page = None
            last_page = None

        logger.info(
            "Converting pages %s → images for OCR …",
            page_indices if page_indices else "all",
        )

        images = convert_from_path(
            str(pdf_path),
            first_page=first_page,
            last_page=last_page,
            dpi=300,
        )

        # Build the set of absolute 0-based indices we want
        if page_indices is not None:
            wanted = set(page_indices)
        else:
            wanted = None

        base_idx = (first_page - 1) if first_page else 0

        for i, img in enumerate(images):
            abs_idx = base_idx + i
            if wanted is not None and abs_idx not in wanted:
                continue

            # ── Tesseract OCR ──────────────────────────────────
            custom_config = f"--psm {self.psm_mode}"
            text = pytesseract.image_to_string(
                img, lang=self.language, config=custom_config
            )

            pages.append(
                PageContent(
                    page_number=abs_idx + 1,
                    text=text,
                    source="ocr",
                    metadata={
                        "ocr_language": self.language,
                        "psm_mode": self.psm_mode,
                        "image_size": img.size,
                        "char_count": len(text),
                    },
                )
            )

        logger.info("OCR completed: %d pages processed.", len(pages))
        return pages
