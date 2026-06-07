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
    # Linux
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    os.path.expanduser("~/.fonts"),
    # Windows
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
    # macOS
    "/System/Library/Fonts",
    "/Library/Fonts",
    os.path.expanduser("~/Library/Fonts"),
]


@lru_cache(maxsize=1)
def _index() -> dict:
    found = {}
    for d in _SEARCH_DIRS:
        if not d or not os.path.isdir(d):
            continue
        for ext in ("*.ttf", "*.otf", "*.ttc"):
            for path in glob.glob(os.path.join(d, "**", ext), recursive=True):
                found.setdefault(os.path.basename(path).lower(), path)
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


def fit_font(text: str, font_path: Optional[str], box_w: float, box_h: float
             ) -> Tuple[ImageFont.FreeTypeFont, int]:
    """Pick the largest size that fits the box height, shrinking if it overflows width."""
    size = max(6, int(box_h * 0.92))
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
