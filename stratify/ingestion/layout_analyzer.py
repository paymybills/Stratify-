"""
Stratify — Layout Analyzer
=================================
Heuristic-based layout segmentation inspired by DocLayNet.
Classifies text regions as title, paragraph, table, list, or figure caption.
"""

from __future__ import annotations

import re
from typing import List, TYPE_CHECKING

from ..config import get_config
from ..utils.logger import get_logger

if TYPE_CHECKING:
    from .router import LayoutRegion, PageContent

logger = get_logger(__name__)


# ── Heuristic patterns ────────────────────────────────────────

_TITLE_PATTERNS = [
    re.compile(r"^(?:chapter|section|part)\s+\d", re.IGNORECASE),
    re.compile(r"^\d+(?:\.\d+)*\s+[A-Z]"),              # "1.2 Introduction"
    re.compile(r"^[A-Z][A-Z\s]{4,}$"),                   # ALL-CAPS short line
]

_LIST_PATTERN = re.compile(
    r"^\s*(?:[-•●◦▪]\s|(?:\d+|[a-zA-Z])[.)]\s)", re.MULTILINE
)

_TABLE_INDICATORS = re.compile(
    r"(?:\|.*\|)|(?:\t.*\t)|(?:\s{2,}\S+\s{2,}\S+)", re.MULTILINE
)

_FIGURE_CAPTION = re.compile(
    r"^(?:fig(?:ure)?|table|chart|graph)\s*\.?\s*\d", re.IGNORECASE
)


class LayoutAnalyzer:
    """
    Rule-based layout segmentation for extracted page text.

    When ``use_heuristics=True`` (default), the analyzer applies a cascade
    of regex / statistical heuristics to classify contiguous text blocks.
    This mirrors the region taxonomy of DocLayNet without requiring a
    heavy vision model at inference time.
    """

    def __init__(self):
        self.cfg = get_config().layout

    def analyze(self, page: "PageContent") -> List["LayoutRegion"]:
        """
        Segment a single page into classified layout regions.

        Parameters
        ----------
        page : PageContent
            The page to analyze.

        Returns
        -------
        list[LayoutRegion]
            Ordered list of regions found on the page.
        """
        from .router import LayoutRegion

        if not page.text.strip():
            return []

        blocks = self._split_into_blocks(page.text)
        regions: list[LayoutRegion] = []

        for block in blocks:
            region_type = self._classify_block(block)
            regions.append(
                LayoutRegion(
                    region_type=region_type,
                    text=block,
                    confidence=self._heuristic_confidence(region_type, block),
                )
            )

        return regions

    # ── Block splitting ────────────────────────────────────────

    @staticmethod
    def _split_into_blocks(text: str) -> List[str]:
        """
        Split page text into contiguous blocks separated by blank lines
        or significant whitespace gaps.
        """
        raw_blocks = re.split(r"\n\s*\n", text)
        return [b.strip() for b in raw_blocks if b.strip()]

    # ── Block classification ───────────────────────────────────

    @staticmethod
    def _classify_block(block: str) -> str:
        """Apply heuristic cascade to classify a text block."""
        lines = block.strip().splitlines()
        first_line = lines[0].strip() if lines else ""

        # 1. Figure / table caption
        if _FIGURE_CAPTION.match(first_line):
            return "figure_caption"

        # 2. Title heuristic
        if len(lines) <= 2 and len(first_line) < 100:
            for pat in _TITLE_PATTERNS:
                if pat.match(first_line):
                    return "title"

        # 3. List heuristic
        list_lines = sum(1 for ln in lines if _LIST_PATTERN.match(ln))
        if list_lines / max(len(lines), 1) > 0.5:
            return "list"

        # 4. Table heuristic
        if _TABLE_INDICATORS.search(block):
            tab_lines = sum(1 for ln in lines if "\t" in ln or "  " in ln)
            if tab_lines / max(len(lines), 1) > 0.4:
                return "table"

        # 5. Default → paragraph
        return "paragraph"

    # ── Confidence scoring ─────────────────────────────────────

    @staticmethod
    def _heuristic_confidence(region_type: str, block: str) -> float:
        """
        Assign a rough confidence to the heuristic classification.
        Paragraph is the catch-all, so it gets lower confidence.
        """
        confidence_map = {
            "title": 0.85,
            "list": 0.80,
            "table": 0.75,
            "figure_caption": 0.90,
            "paragraph": 0.70,
        }
        return confidence_map.get(region_type, 0.60)
