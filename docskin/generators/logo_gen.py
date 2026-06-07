"""Procedural fake-logo generator (deterministic, no model weights).

Renders a brand-like mark for the "fake brand marks" replacement: a coloured
emblem (circle) carrying a monogram, plus the fake company name as a wordmark.
Colours are sampled from the original logo so the replacement keeps the page's
palette, but the glyphs/shape share nothing with the real trademark.

Returns a BGRA ndarray so synthesize.py can alpha-composite it over the inpainted
paper (keeping paper texture around the emblem). Pillow 5.4-compatible: uses only
ellipse/rectangle/text (no rounded_rectangle).
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw

from ..fonts import load_font, resolve_font_path

_DEFAULT_PRIMARY = (40, 60, 120)


def _monogram(company_name: str) -> str:
    """1–2 uppercase initials from a (possibly camelCase) company name."""
    parts = re.findall(r"[A-Z][a-z]*|[a-z]+|\d+", company_name)
    letters = [p[0] for p in parts if p[:1].isalpha()]
    if not letters:
        letters = [c for c in company_name if c.isalpha()][:1] or ["A"]
    return "".join(letters[:2]).upper()


def _contrast_text(bg_rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """White or near-black, whichever reads better on the emblem colour."""
    r, g, b = bg_rgb
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    return (20, 20, 20) if luma > 150 else (245, 245, 245)


def render_logo(width: int, height: int, company_name: str,
                colors: Optional[List[Tuple[int, int, int]]] = None,
                font_path: Optional[str] = None,
                wordmark: bool = True) -> np.ndarray:
    """Render a fake logo into a (height, width, 4) BGRA array.

    `colors` are RGB tuples (dominant colours of the original logo); colors[0]
    becomes the emblem fill. `font_path` defaults to a bold sans face.
    """
    width = max(8, int(width))
    height = max(8, int(height))
    primary = tuple(int(c) for c in (colors[0] if colors else _DEFAULT_PRIMARY))[:3]
    font_path = font_path or resolve_font_path(serif=False, bold=True)

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Emblem: a filled circle on the left, sized to the box height.
    mark = min(height, width)
    pad = max(1, int(mark * 0.06))
    cx0, cy0 = pad, pad
    cx1, cy1 = mark - pad, mark - pad
    draw.ellipse([cx0, cy0, cx1, cy1], fill=primary + (255,))

    mono = _monogram(company_name)
    mono_col = _contrast_text(primary)
    mfont = load_font(font_path, int((cy1 - cy0) * 0.55))
    try:
        tb = mfont.getbbox(mono)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.text(((cx0 + cx1) / 2 - tw / 2 - tb[0], (cy0 + cy1) / 2 - th / 2 - tb[1]),
                  mono, font=mfont, fill=mono_col + (255,))
    except Exception:
        pass

    # Wordmark: company name to the right of the emblem, vertically centred.
    if wordmark and width > mark * 1.3:
        wx = mark + max(2, int(mark * 0.12))
        avail_w = width - wx - pad
        size = max(6, int(height * 0.5))
        for _ in range(40):
            wfont = load_font(font_path, size)
            try:
                w_len = wfont.getlength(company_name)
            except Exception:
                w_len = wfont.getbbox(company_name)[2]
            if w_len <= avail_w or size <= 6:
                break
            size -= 1
        try:
            wb = wfont.getbbox(company_name)
            wh = wb[3] - wb[1]
            draw.text((wx, height / 2 - wh / 2 - wb[1]), company_name,
                      font=wfont, fill=primary + (255,))
        except Exception:
            pass

    rgba = np.array(img)  # RGBA
    bgra = rgba[..., [2, 1, 0, 3]]
    return np.ascontiguousarray(bgra)
