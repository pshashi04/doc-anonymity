"""Stage 5 — Synthesize (deterministic tier).

1. Mask every original text box + figure/logo region and inpaint to erase the
   real ink/graphics while keeping paper texture (cv2 Telea inpainting).
2. Repaint:
   - figures: a synthetic replacement from the configured FigureSynth (diffusion
     or procedural), preserving the region's size/position/palette;
   - logos: a procedural brand mark (emblem + monogram + fake company wordmark)
     alpha-composited over the cleaned paper;
   - text lines and table cells: the synthetic text rendered with the matched
     font/size/colour, fit to each box.

The diffusion scene-text-editing path (later phase) plugs in here behind the same
input/output contract (IDR + page image).
"""
from __future__ import annotations

from typing import Optional
import numpy as np
import cv2
from PIL import Image, ImageDraw

from ..idr import Document, Element
from ..fonts import fit_font
from ..generators.logo_gen import render_logo
from ..generators.figure_gen import FigureSynth


def _ibox(el: Element):
    x, y, w, h = el.bbox_aabb
    return int(round(x)), int(round(y)), int(round(w)), int(round(h))


def _text_mask(doc: Document, shape) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype="uint8")
    for el in doc.pages[0].all_elements():
        if el.type == "word":
            x, y, w, h = _ibox(el)
            pad = max(1, int(h * 0.12))
            cv2.rectangle(mask, (x - pad, y - pad), (x + w + pad, y + h + pad), 255, -1)
        elif el.type in ("figure", "logo"):
            x, y, w, h = _ibox(el)
            cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
    return mask


def _alpha_paste(dst_bgr: np.ndarray, x: int, y: int, bgra: np.ndarray) -> None:
    H, W = dst_bgr.shape[:2]
    h, w = bgra.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = bgra[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = sub[..., 3:4].astype(np.float32) / 255.0
    roi = dst_bgr[y0:y1, x0:x1].astype(np.float32)
    dst_bgr[y0:y1, x0:x1] = (sub[..., :3].astype(np.float32) * alpha
                             + roi * (1 - alpha)).astype(np.uint8)


def _paste(dst_bgr: np.ndarray, x: int, y: int, src_bgr: np.ndarray) -> None:
    H, W = dst_bgr.shape[:2]
    h, w = src_bgr.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    dst_bgr[y0:y1, x0:x1] = src_bgr[y0 - y:y1 - y, x0 - x:x1 - x]


def _draw_text_box(draw: ImageDraw.ImageDraw, el: Element) -> None:
    x, y, w, h = el.bbox_aabb
    text = el.synthetic.text
    if not text:
        return
    font, _ = fit_font(text, el.style.font_path, w, h)
    color = el.style.color_rgb or (0, 0, 0)
    try:
        tb = font.getbbox(text)
        th = tb[3] - tb[1]
        ty = y + (h - th) / 2 - tb[1]
    except Exception:
        ty = y
    draw.text((x, ty), text, font=font, fill=tuple(color))


def synthesize(page_bgr: np.ndarray, doc: Document,
               figure_synth: Optional[FigureSynth] = None, seed: int = 0) -> np.ndarray:
    page = doc.pages[0]
    mask = _text_mask(doc, page_bgr.shape)
    cleaned = cv2.inpaint(page_bgr, mask, 3, cv2.INPAINT_TELEA)

    # 1) figure replacements (paste opaque, palette/size-preserving)
    for el in page.all_elements():
        if el.type != "figure":
            continue
        x, y, w, h = _ibox(el)
        if w < 2 or h < 2:
            continue
        region = page_bgr[max(0, y):y + h, max(0, x):x + w]
        if figure_synth is None or region.size == 0:
            continue
        colors = el.style.dominant_colors
        rep = figure_synth.generate(region, colors=colors, seed=seed)
        if rep.shape[:2] != (h, w):
            rep = cv2.resize(rep, (max(1, w), max(1, h)))
        _paste(cleaned, x, y, rep)
        el.synthetic.asset_ref = el.synthetic.asset_ref or f"{el.id}.png"

    # 2) logo brand marks (alpha over cleaned paper)
    for el in page.all_elements():
        if el.type != "logo":
            continue
        x, y, w, h = _ibox(el)
        if w < 2 or h < 2:
            continue
        company = el.synthetic.text or "Acme"
        bgra = render_logo(w, h, company, colors=el.style.dominant_colors,
                           font_path=el.style.font_path)
        _alpha_paste(cleaned, x, y, bgra)
        el.synthetic.asset_ref = el.synthetic.asset_ref or f"{el.id}.png"

    # 3) text (lines + table cells)
    pil = Image.fromarray(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for el in page.all_elements():
        if el.type in ("text_line", "cell"):
            _draw_text_box(draw, el)

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
