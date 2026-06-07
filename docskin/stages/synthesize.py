"""Stage 5 — Synthesize (deterministic tier).

1. Mask all original content (text words, table cells, figure/logo regions) and
   inpaint to erase the real ink/imagery while keeping paper texture.
2. Re-draw table grid lines crisply from recovered line positions.
3. Render synthetic text into text_lines and table cells (matched font/colour).
4. Paste procedurally generated synthetic logos/figures into their boxes.

Generated figure/logo assets are written to `asset_dir` and referenced from the
IDR (synthetic.asset_ref). The diffusion scene-text-editing + inpainting path
(Phase 3) is an alternative synthesizer behind this same (page, IDR) contract.
"""
from __future__ import annotations

import os
from typing import List
import numpy as np
import cv2
from PIL import Image, ImageDraw

from ..idr import Document, Page, Element
from ..fonts import fit_font
from ..generators.figure_gen import make_logo, make_figure


def _draw_text_in_box(draw: ImageDraw.ImageDraw, el: Element) -> None:
    if not el.synthetic.text:
        return
    x, y, w, h = el.bbox_aabb
    text = el.synthetic.text
    font, fsize = fit_font(text, el.style.font_path, max(1.0, w * 0.96), h,
                           max_size=el.style.font_size_px)
    color = el.style.color_rgb or (0, 0, 0)
    try:
        tb = font.getbbox(text)
        th = tb[3] - tb[1]
        # vertically center the (possibly small) text within the box
        ty = y + (h - th) / 2 - tb[1]
    except Exception:
        ty = y
    draw.text((x + max(1, w * 0.02), ty), text, font=font, fill=tuple(color))


def _bg_color_rgb(page_bgr: np.ndarray) -> tuple:
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    bright = page_bgr[gray > 200]
    if bright.size == 0:
        return (255, 255, 255)
    b, g, r = np.median(bright.reshape(-1, 3), axis=0)
    return (int(r), int(g), int(b))


def _build_mask(page: Page, shape) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype="uint8")
    for el in page.all_elements():
        if el.type == "word":
            x, y, w, h = [int(round(v)) for v in el.bbox_aabb]
            pad = max(1, int(h * 0.12))
            cv2.rectangle(mask, (x - pad, y - pad), (x + w + pad, y + h + pad), 255, -1)
        elif el.type in ("figure", "logo"):
            x, y, w, h = [int(round(v)) for v in el.bbox_aabb]
            cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
    return mask


def _paste_asset(out: np.ndarray, el: Element, asset_dir: str,
                 library=None, rng=None) -> None:
    x, y, w, h = [int(round(v)) for v in el.bbox_aabb]
    w, h = max(1, w), max(1, h)
    category = el.style.category or el.type
    asset = None
    source = "procedural"
    if library is not None and getattr(library, "available", False):
        asset = library.pick(category, w, h, rng)
        if asset is not None:
            source = "library"
    if asset is None:                                   # fallback: procedural art
        asset = make_logo(w, h) if el.type == "logo" else make_figure(w, h, category)
    a = cv2.cvtColor(np.array(asset.resize((w, h))), cv2.COLOR_RGB2BGR)
    H, W = out.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    out[y0:y1, x0:x1] = a[0:y1 - y0, 0:x1 - x0]
    ref = os.path.join(asset_dir, f"{el.id}.png")
    asset.save(ref)
    el.synthetic.asset_ref = ref
    el.synthetic.field_type = source


def synthesize(page_bgr: np.ndarray, doc: Document, asset_dir: str = "assets",
               library=None, rng=None) -> np.ndarray:
    page = doc.pages[0]
    os.makedirs(asset_dir, exist_ok=True)

    mask = _build_mask(page, page_bgr.shape)
    cleaned = cv2.inpaint(page_bgr, mask, 3, cv2.INPAINT_TELEA)
    bg_rgb = _bg_color_rgb(page_bgr)

    figs = [el for el in page.elements if el.type in ("figure", "logo")]
    bg_figs = [el for el in figs if el.meta.get("is_background")]
    fg_figs = [el for el in figs if not el.meta.get("is_background")]

    # 1. background illustrations FIRST, so replaced text renders on top of them
    for el in bg_figs:
        _paste_asset(cleaned, el, asset_dir, library=library, rng=rng)

    pil = Image.fromarray(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    # 2. text_lines
    for el in page.elements:
        if el.type == "text_line":
            _draw_text_in_box(draw, el)

    # 3. tables: clear cells with paper colour, redraw grid (ruled only), render cell text
    for el in page.elements:
        if el.type != "table":
            continue
        for row in el.children:
            for cell in row.children:
                x, y, w, h = [int(round(v)) for v in cell.bbox_aabb]
                draw.rectangle([x + 2, y + 2, x + w - 2, y + h - 2], fill=bg_rgb)
        rows = el.meta.get("row_lines", [])
        cols = el.meta.get("col_lines", [])
        lc = tuple(el.meta.get("line_color_rgb", [120, 120, 120]))
        borderless = el.meta.get("borderless", False)
        if rows and cols and not borderless:
            x0, x1 = min(cols), max(cols)
            y0, y1 = min(rows), max(rows)
            for ry in rows:
                draw.line([(x0, ry), (x1, ry)], fill=lc, width=2)
            for cx in cols:
                draw.line([(cx, y0), (cx, y1)], fill=lc, width=2)
        for row in el.children:
            for cell in row.children:
                _draw_text_in_box(draw, cell)

    out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    # 4. foreground figures / logos on top
    for el in fg_figs:
        _paste_asset(out, el, asset_dir, library=library, rng=rng)

    return out
