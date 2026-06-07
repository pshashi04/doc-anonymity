"""Stage 3 — Analyze. OCR + tables + figures/illustrations -> IDR.

Word ownership:
  - inside a table cell      -> cell child
  - inside a FOREGROUND figure/logo (small, opaque) -> dropped (replaced wholesale)
  - inside a BACKGROUND illustration (large cover art) -> KEPT and rendered on top
  - otherwise                -> grouped into a text_line (geometric grouping, so
                                multi-pass OCR words combine correctly)
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple, Optional
import numpy as np
import cv2

from ..idr import (Document, Page, Element, Style, OriginalContent,
                   Background, new_id)
from ..adapters.ocr_base import OCRAdapter, OCRWord
from ..adapters.table_base import TableAdapter, TableRegion
from ..adapters.figure_base import FigureAdapter, FigureRegion
from ..fonts import resolve_font_path

BBox = Tuple[float, float, float, float]


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _center_in(box: BBox, region: BBox) -> bool:
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    rx, ry, rw, rh = region
    return rx <= cx <= rx + rw and ry <= cy <= ry + rh


def _sample_ink_color(page: np.ndarray, box: BBox) -> Tuple[int, int, int]:
    x, y, w, h = [int(round(v)) for v in box]
    Hh, Ww = page.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(Ww, x + w), min(Hh, y + h)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0)
    crop = page[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = gray[mask == 0]; light = gray[mask == 255]
    sel = (mask == 0) if (dark.size and (not light.size or dark.mean() < light.mean())) else (mask == 255)
    pix = crop[sel]
    if pix.size == 0:
        return (0, 0, 0)
    b, g, r = pix.mean(axis=0)
    return (int(r), int(g), int(b))


def _is_serif(page: np.ndarray, box: BBox) -> bool:
    x, y, w, h = [int(round(v)) for v in box]
    crop = page[max(0, y):y + h, max(0, x):x + w]
    if crop.size == 0:
        return False
    edges = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 50, 150)
    return (edges > 0).mean() > 0.18


def _line_style(page: np.ndarray, box: BBox, size_px: float, bold: bool = False) -> Style:
    serif = _is_serif(page, box)
    return Style(font_family=("serif" if serif else "sans"),
                 font_path=resolve_font_path(serif=serif, bold=bold),
                 font_size_px=size_px,
                 color_rgb=_sample_ink_color(page, box),
                 weight=("bold" if bold else "normal"))


def _group_text_lines(words: List[OCRWord]) -> List[List[OCRWord]]:
    """Group words into lines by vertical proximity, splitting on large x-gaps."""
    if not words:
        return []
    mh = float(np.median([w.bbox[3] for w in words]))
    y_tol = 0.6 * mh
    rows: List[dict] = []
    for w in sorted(words, key=lambda w: w.bbox[1] + w.bbox[3] / 2.0):
        yc = w.bbox[1] + w.bbox[3] / 2.0
        placed = False
        for r in rows:
            if abs(r["yc"] - yc) <= max(y_tol, 0.5 * w.bbox[3]):
                r["ws"].append(w)
                r["yc"] = (r["yc"] * len(r["ws"]) + yc) / (len(r["ws"]) + 1)
                placed = True
                break
        if not placed:
            rows.append({"yc": yc, "ws": [w]})
    lines: List[List[OCRWord]] = []
    for r in rows:
        ws = sorted(r["ws"], key=lambda w: w.bbox[0])
        seg = [ws[0]]
        for prev, cur in zip(ws, ws[1:]):
            gap = cur.bbox[0] - (prev.bbox[0] + prev.bbox[2])
            if gap > 3.0 * max(prev.bbox[3], cur.bbox[3]):
                lines.append(seg); seg = [cur]
            else:
                seg.append(cur)
        lines.append(seg)
    return lines


def analyze(page_bgr: np.ndarray, ocr: OCRAdapter, doc_id: str,
            table_adapter: Optional[TableAdapter] = None,
            figure_adapter: Optional[FigureAdapter] = None) -> Document:
    H, W = page_bgr.shape[:2]
    words: List[OCRWord] = ocr.recognize(page_bgr)
    text_boxes = [w.bbox for w in words]

    tables: List[TableRegion] = table_adapter.detect(page_bgr, words) if table_adapter else []
    table_boxes = [t.bbox for t in tables]
    figures: List[FigureRegion] = (
        figure_adapter.detect(page_bgr, text_boxes, table_boxes) if figure_adapter else [])
    fg_boxes = [f.bbox for f in figures if not f.is_background]  # drop text in these

    page = Page(page_id=0, width_px=W, height_px=H,
                background=Background(color_rgb=(255, 255, 255)))
    el_n = word_n = 0

    # assign words
    cell_words: Dict[Tuple[int, int], List[OCRWord]] = {}
    text_words: List[OCRWord] = []
    for w in words:
        owner = next((ti for ti, t in enumerate(tables) if _center_in(w.bbox, t.bbox)), None)
        if owner is not None:
            t = tables[owner]
            ci = next((k for k, c in enumerate(t.cells) if _center_in(w.bbox, c.bbox)), None)
            if ci is not None:
                cell_words.setdefault((owner, ci), []).append(w)
            continue
        if any(_center_in(w.bbox, fb) for fb in fg_boxes):
            continue
        text_words.append(w)

    ro = 0
    # text_line elements (geometric grouping)
    for ws in _group_text_lines(text_words):
        ws = sorted(ws, key=lambda w: w.bbox[0])
        xs = [w.bbox[0] for w in ws]; ys = [w.bbox[1] for w in ws]
        x2 = [w.bbox[0] + w.bbox[2] for w in ws]; y2 = [w.bbox[1] + w.bbox[3] for w in ws]
        box = (min(xs), min(ys), max(x2) - min(xs), max(y2) - min(ys))
        size_px = float(np.median([w.bbox[3] for w in ws]))
        text = " ".join(w.text for w in ws)
        style = _line_style(page_bgr, box, size_px)
        line_el = Element(id=new_id("line", el_n), type="text_line", bbox_aabb=box,
                          reading_order_idx=ro, style=style,
                          original=OriginalContent(text=text, content_hash=_hash(text)))
        el_n += 1; ro += 1
        for w in ws:
            line_el.children.append(Element(
                id=new_id("word", word_n), type="word", bbox_aabb=w.bbox,
                style=Style(font_path=style.font_path, font_size_px=float(w.bbox[3]),
                            color_rgb=style.color_rgb),
                original=OriginalContent(text=w.text, confidence=w.confidence,
                                         content_hash=_hash(w.text))))
            word_n += 1
        page.elements.append(line_el)

    # table elements
    for ti, t in enumerate(tables):
        line_color = _sample_ink_color(page_bgr, t.bbox)
        tbl = Element(id=new_id("table", el_n), type="table", bbox_aabb=t.bbox,
                      reading_order_idx=ro,
                      meta={"row_lines": t.row_lines, "col_lines": t.col_lines,
                            "line_color_rgb": list(line_color), "borderless": t.borderless})
        el_n += 1; ro += 1
        all_heights = [w.bbox[3] for ci in range(len(t.cells))
                       for w in cell_words.get((ti, ci), [])]
        tbl_size = float(np.median(all_heights)) if all_heights else 22.0
        rows_map: Dict[int, Element] = {}
        for ci, cell in enumerate(t.cells):
            ws = sorted(cell_words.get((ti, ci), []), key=lambda w: w.bbox[0])
            ws = [w for w in ws if any(ch.isalnum() for ch in w.text)]
            ctext = " ".join(w.text for w in ws)
            cstyle = _line_style(page_bgr, cell.bbox, tbl_size, bold=cell.is_header)
            cell_el = Element(id=new_id("cell", el_n), type="cell", bbox_aabb=cell.bbox,
                              style=cstyle,
                              meta={"row": cell.row, "col": cell.col, "header": cell.is_header},
                              original=OriginalContent(text=ctext, content_hash=_hash(ctext)))
            el_n += 1
            if cell.row not in rows_map:
                rows_map[cell.row] = Element(id=new_id("row", el_n), type="row",
                    bbox_aabb=(t.bbox[0], cell.bbox[1], t.bbox[2], cell.bbox[3]),
                    meta={"row": cell.row})
                el_n += 1
            rows_map[cell.row].children.append(cell_el)
        for r in sorted(rows_map):
            tbl.children.append(rows_map[r])
        tbl.meta["n_cols"] = max((c.col for c in t.cells), default=0) + 1
        page.elements.append(tbl)

    # figure / logo / illustration elements
    for f in figures:
        et = "logo" if f.category == "logo" else "figure"
        page.elements.append(Element(
            id=new_id(et, el_n), type=et, bbox_aabb=f.bbox, reading_order_idx=ro,
            z_order=(-1 if f.is_background else 1),
            style=Style(category=f.category),
            meta={"is_background": f.is_background},
            original=OriginalContent(content_hash="figure")))
        el_n += 1; ro += 1

    return Document(doc_id=doc_id, source_type="image", pages=[page])
