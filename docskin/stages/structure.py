"""Structure helpers shared by analyze — tables and figures/logos.

Turns table-structure and layout-detection results (from the adapters) into IDR
elements, and partitions the page's OCR words so table words become cell content
instead of free text lines. Also hosts the small imaging helpers (ink colour,
serif guess, dominant colours) reused by analyze for plain text lines too.

No model weights here; this is pure post-processing over adapter outputs.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import cv2

from ..idr import Element, Style, OriginalContent, new_id
from ..adapters.ocr_base import OCRWord
from ..adapters.table_base import TableStructure, Cell
from ..adapters.layout_base import LayoutRegion
from ..fonts import resolve_font_path

BBox = Tuple[float, float, float, float]

# Layout labels that represent a replaceable graphic (a logo lives inside one of
# these too). DocLayout-YOLO emits "figure"; other detectors may add synonyms.
_GRAPHIC_LABELS = {"figure", "image", "picture", "logo"}


# --------------------------------------------------------------------------- #
# small shared imaging helpers (used by analyze for lines, here for cells)
# --------------------------------------------------------------------------- #
def text_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def sample_ink_color(page: np.ndarray, box: BBox) -> Tuple[int, int, int]:
    x, y, w, h = [int(round(v)) for v in box]
    H, W = page.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0)
    crop = page[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink_dark = gray[mask == 0]
    ink_light = gray[mask == 255]
    if ink_dark.size and (not ink_light.size or ink_dark.mean() < ink_light.mean()):
        sel = mask == 0
    else:
        sel = mask == 255
    pix = crop[sel]
    if pix.size == 0:
        return (0, 0, 0)
    b, g, r = pix.mean(axis=0)
    return (int(r), int(g), int(b))


def is_serif(page: np.ndarray, box: BBox) -> bool:
    x, y, w, h = [int(round(v)) for v in box]
    crop = page[max(0, y):y + h, max(0, x):x + w]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return (edges > 0).mean() > 0.18


def dominant_colors(page: np.ndarray, box: BBox, k: int = 3
                    ) -> List[Tuple[int, int, int]]:
    """Top-k dominant RGB colours of a region (k-means over subsampled pixels)."""
    x, y, w, h = [int(round(v)) for v in box]
    H, W = page.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return [(128, 128, 128)]
    crop = page[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    if crop.shape[0] > 4000:
        idx = np.linspace(0, crop.shape[0] - 1, 4000).astype(int)
        crop = crop[idx]
    k = int(max(1, min(k, crop.shape[0])))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    try:
        _, labels, centers = cv2.kmeans(crop, k, None, crit, 3,
                                        cv2.KMEANS_PP_CENTERS)
    except Exception:
        mean = crop.mean(axis=0)
        return [(int(mean[2]), int(mean[1]), int(mean[0]))]
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)
    out = []
    for i in order:
        b, g, r = centers[i]
        out.append((int(r), int(g), int(b)))  # BGR center -> RGB
    return out


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def _center(box: BBox) -> Tuple[float, float]:
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def _overlap_area(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _contains_center(outer: BBox, inner: BBox) -> bool:
    cx, cy = _center(inner)
    x, y, w, h = outer
    return x <= cx <= x + w and y <= cy <= y + h


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def build_tables(structures: List[TableStructure], words: List[OCRWord],
                 page_bgr: np.ndarray, counters: Dict[str, int]
                 ) -> Tuple[List[Element], Set[int]]:
    """Build table -> row -> cell -> word elements; return (elements, consumed
    word indices). Words whose centre lies in a table region are consumed."""
    elements: List[Element] = []
    consumed: Set[int] = set()

    for ts in structures:
        # claim every word centred inside the table region
        in_table = [i for i, w in enumerate(words)
                    if _contains_center(ts.bbox, w.bbox)]
        if not ts.cells:
            continue
        consumed.update(in_table)

        table_el = Element(id=_nid(counters, "table"), type="table",
                           bbox_aabb=ts.bbox)
        # group cells by row_index into row elements
        by_row: Dict[int, List[Cell]] = {}
        for cell in ts.cells:
            by_row.setdefault(cell.row_index, []).append(cell)

        for ri in sorted(by_row.keys()):
            row_cells = sorted(by_row[ri], key=lambda c: c.col_index)
            rx0 = min(c.bbox[0] for c in row_cells)
            ry0 = min(c.bbox[1] for c in row_cells)
            rx1 = max(c.bbox[0] + c.bbox[2] for c in row_cells)
            ry1 = max(c.bbox[1] + c.bbox[3] for c in row_cells)
            row_el = Element(id=_nid(counters, "row"), type="row",
                             bbox_aabb=(rx0, ry0, rx1 - rx0, ry1 - ry0),
                             row_index=ri)
            for cell in row_cells:
                cell_el = _build_cell(cell, in_table, words, page_bgr, counters)
                row_el.children.append(cell_el)
            table_el.children.append(row_el)
        elements.append(table_el)

    return elements, consumed


def _build_cell(cell: Cell, candidate_idx: List[int], words: List[OCRWord],
                page_bgr: np.ndarray, counters: Dict[str, int]) -> Element:
    color = sample_ink_color(page_bgr, cell.bbox)
    serif = is_serif(page_bgr, cell.bbox)
    font_path = resolve_font_path(serif=serif, bold=cell.is_header)
    cell_el = Element(
        id=_nid(counters, "cell"), type="cell", bbox_aabb=cell.bbox,
        row_index=cell.row_index, col_index=cell.col_index,
        row_span=cell.row_span, col_span=cell.col_span, is_header=cell.is_header,
        style=Style(font_family=("serif" if serif else "sans"),
                    font_path=font_path,
                    font_size_px=max(8.0, cell.bbox[3] * 0.6),
                    color_rgb=color,
                    weight=("bold" if cell.is_header else "normal")),
    )
    # assign words whose centre falls in this cell (in reading order, left->right)
    here = [i for i in candidate_idx if _contains_center(cell.bbox, words[i].bbox)]
    here.sort(key=lambda i: (words[i].bbox[1], words[i].bbox[0]))
    for i in here:
        w = words[i]
        cell_el.children.append(Element(
            id=_nid(counters, "word"), type="word", bbox_aabb=w.bbox,
            style=Style(font_path=font_path, font_size_px=float(w.bbox[3]),
                        color_rgb=color),
            original=OriginalContent(text=w.text, confidence=w.confidence,
                                     content_hash=text_hash(w.text)),
        ))
    if cell_el.children:
        txt = " ".join(c.original.text for c in cell_el.children if c.original)
        cell_el.original = OriginalContent(text=txt, content_hash=text_hash(txt))
    return cell_el


# --------------------------------------------------------------------------- #
# figures / logos
# --------------------------------------------------------------------------- #
def classify_region(region: LayoutRegion, page_w: int, page_h: int) -> str:
    """logo vs figure: small graphics in the header band read as logos."""
    x, y, w, h = region.bbox
    area_frac = (w * h) / float(max(1, page_w * page_h))
    cy = y + h / 2.0
    top = cy < 0.22 * page_h
    small = area_frac < 0.06
    if small and top:
        return "logo"
    if small and (w > h) and area_frac < 0.03:
        return "logo"
    return "figure"


def build_figures(regions: List[LayoutRegion], page_bgr: np.ndarray,
                  counters: Dict[str, int], words: List[OCRWord],
                  include_logos: bool = True, include_figures: bool = True
                  ) -> Tuple[List[Element], Set[int]]:
    """Build figure/logo elements from layout regions; consume any words whose
    centre falls inside a replaced region (their text would otherwise leak)."""
    H, W = page_bgr.shape[:2]
    elements: List[Element] = []
    consumed: Set[int] = set()
    for reg in regions:
        # Only graphic "figure" regions are replaceable; text/table/caption
        # labels (title, plain text, table, figure caption, …) are left for the
        # OCR/table paths. (Logo vs figure is decided below.)
        if reg.label not in _GRAPHIC_LABELS:
            continue
        kind = classify_region(reg, W, H)
        if kind == "logo" and not include_logos:
            continue
        if kind == "figure" and not include_figures:
            continue
        colors = dominant_colors(page_bgr, reg.bbox, k=3)
        el = Element(
            id=_nid(counters, kind), type=kind, bbox_aabb=reg.bbox,
            style=Style(category=kind, dominant_colors=colors),
        )
        for i, w in enumerate(words):
            if _contains_center(reg.bbox, w.bbox):
                consumed.add(i)
        elements.append(el)
    return elements, consumed


def _nid(counters: Dict[str, int], prefix: str) -> str:
    n = counters.get(prefix, 0)
    counters[prefix] = n + 1
    return new_id(prefix, n)
