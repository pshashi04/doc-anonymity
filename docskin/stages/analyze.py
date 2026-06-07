"""Stage 3 — Analyze. OCR + structure -> IDR.

Produces (a) table -> row -> cell -> word trees from the table adapter, (b)
figure/logo elements from the layout adapter, and (c) plain text_line/word
elements from whatever OCR words are left over. Words claimed by a table cell or
covered by a replaced figure/logo are removed from the free-text grouping so they
are never double-rendered (and figure/logo text can't leak).

Font family is guessed coarsely (serif vs sans); size comes from box height;
colour is sampled from the ink pixels. Imaging helpers live in structure.py and
are shared with cell construction. A true font-ID model is a later swap.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from ..idr import (Document, Page, Element, Style, OriginalContent,
                   Background, new_id)
from ..adapters.ocr_base import OCRAdapter, OCRWord
from ..adapters.table_base import TableAdapter
from ..adapters.layout_base import LayoutAdapter
from ..fonts import resolve_font_path
from . import structure
from .structure import sample_ink_color, is_serif, text_hash


def _build_text_lines(words: List[OCRWord], page_bgr: np.ndarray,
                      counters: Dict[str, int]) -> List[Element]:
    """Original Phase-1 line grouping, restricted to non-structured words."""
    lines: Dict[Tuple[int, int, int], List[OCRWord]] = {}
    for w in words:
        lines.setdefault(w.line_key, []).append(w)

    elements: List[Element] = []
    for lk in sorted(lines.keys()):
        ws_sorted = sorted(lines[lk], key=lambda w: w.bbox[0])
        xs = [w.bbox[0] for w in ws_sorted]
        ys = [w.bbox[1] for w in ws_sorted]
        x2 = [w.bbox[0] + w.bbox[2] for w in ws_sorted]
        y2 = [w.bbox[1] + w.bbox[3] for w in ws_sorted]
        line_box = (min(xs), min(ys), max(x2) - min(xs), max(y2) - min(ys))
        line_text = " ".join(w.text for w in ws_sorted)

        size_px = float(np.median([w.bbox[3] for w in ws_sorted]))
        serif = is_serif(page_bgr, line_box)
        color = sample_ink_color(page_bgr, line_box)
        font_path = resolve_font_path(serif=serif, bold=False)

        line_el = Element(
            id=structure._nid(counters, "line"), type="text_line",
            bbox_aabb=line_box,
            style=Style(font_family=("serif" if serif else "sans"),
                        font_path=font_path, font_size_px=size_px,
                        color_rgb=color),
            original=OriginalContent(text=line_text, content_hash=text_hash(line_text)),
        )
        for w in ws_sorted:
            line_el.children.append(Element(
                id=structure._nid(counters, "word"), type="word",
                bbox_aabb=w.bbox,
                style=Style(font_path=font_path, font_size_px=float(w.bbox[3]),
                            color_rgb=color),
                original=OriginalContent(text=w.text, confidence=w.confidence,
                                         content_hash=text_hash(w.text)),
            ))
        elements.append(line_el)
    return elements


def analyze(page_bgr: np.ndarray, ocr: OCRAdapter, doc_id: str,
            table_adapter: Optional[TableAdapter] = None,
            layout_adapter: Optional[LayoutAdapter] = None,
            include_logos: bool = True, include_figures: bool = True) -> Document:
    words: List[OCRWord] = ocr.recognize(page_bgr)
    H, W = page_bgr.shape[:2]
    counters: Dict[str, int] = {}

    consumed: set = set()
    structured: List[Element] = []

    # Figures / logos first (so their text is claimed before table/line grouping).
    if layout_adapter is not None and (include_logos or include_figures):
        regions = layout_adapter.detect(page_bgr)
        fig_els, fig_consumed = structure.build_figures(
            regions, page_bgr, counters, words,
            include_logos=include_logos, include_figures=include_figures)
        structured.extend(fig_els)
        consumed |= fig_consumed

    # Tables.
    if table_adapter is not None:
        table_structs = table_adapter.detect(page_bgr)
        table_els, tbl_consumed = structure.build_tables(
            table_structs, words, page_bgr, counters)
        structured.extend(table_els)
        consumed |= tbl_consumed

    # Remaining words -> plain text lines.
    free_words = [w for i, w in enumerate(words) if i not in consumed]
    line_els = _build_text_lines(free_words, page_bgr, counters)

    # Assemble page; reading order by top-left position across all top elements.
    top_elements = line_els + structured
    top_elements.sort(key=lambda e: (round(e.bbox_aabb[1] / 10.0), e.bbox_aabb[0]))
    for idx, el in enumerate(top_elements):
        el.reading_order_idx = idx

    page = Page(page_id=0, width_px=W, height_px=H,
                background=Background(color_rgb=(255, 255, 255)),
                elements=top_elements)
    return Document(doc_id=doc_id, source_type="image", pages=[page])
