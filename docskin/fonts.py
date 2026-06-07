"""Font resolution for the deterministic synthesis tier.

Phase 1 does not do true font *identification* (that's a Phase 2 model). It
matches by coarse metrics: serif-vs-sans guess + size derived from box height,
then fits the rendered width to the original box.
"""
from __future__ import annotations

import glob
import os
from functools import lru_cache
from typing import Optional, Tuple
from PIL import ImageFont

_SEARCH_DIRS = [
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    os.path.expanduser("~/.fonts"),
]


@lru_cache(maxsize=1)
def _index() -> dict:
    found = {}
    for d in _SEARCH_DIRS:
        for path in glob.glob(os.path.join(d, "**", "*.ttf"), recursive=True):
            found[os.path.basename(path).lower()] = path
    return found


def _first(*names: str) -> Optional[str]:
    idx = _index()
    for n in names:
        if n.lower() in idx:
            return idx[n.lower()]
    # loose contains-match fallback
    for n in names:
        for k, v in idx.items():
            if n.lower().replace(".ttf", "") in k:
                return v
    return None


def resolve_font_path(serif: bool, bold: bool) -> Optional[str]:
    if serif:
        cands = (("DejaVuSerif-Bold.ttf", "timesbd.ttf") if bold
                 else ("DejaVuSerif.ttf", "times.ttf"))
    else:
        cands = (("DejaVuSans-Bold.ttf", "arialbd.ttf") if bold
                 else ("DejaVuSans.ttf", "arial.ttf"))
    return _first(*cands) or _first("DejaVuSans.ttf") or None


def load_font(path: Optional[str], size_px: int) -> ImageFont.FreeTypeFont:
    size_px = max(6, int(size_px))
    if path:
        try:
            return ImageFont.truetype(path, size_px)
        except Exception:
            pass
    return ImageFont.load_default()


def fit_font(text: str, font_path: Optional[str], box_w: float, box_h: float,
             max_size: Optional[float] = None
             ) -> Tuple[ImageFont.FreeTypeFont, int]:
    """Largest size fitting the box height (capped at max_size), shrunk to fit width."""
    start = int(box_h * 0.92)
    if max_size:
        start = min(start, int(round(max_size)))
    size = max(6, start)
    for _ in range(40):
        font = load_font(font_path, size)
        try:
            w = font.getlength(text)
        except Exception:
            w = font.getbbox(text)[2]
        if w <= box_w * 1.02 or size <= 6:
            return font, size
        size -= 1
    return load_font(font_path, 6), 6
