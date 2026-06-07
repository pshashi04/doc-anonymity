"""Procedural synthetic figure/logo generation (deterministic tier).

Generates entirely synthetic replacements that fill a target box:
  - make_logo:  geometric mark + a fake brand word in a stylized font
  - make_figure: abstract shapes / gradient, or a random bar/line chart

No real imagery is used, so output is copyright- and PII-free by construction.
A diffusion inpainting backend (Phase 3) replaces these behind the same call.
"""
from __future__ import annotations

import random
from typing import Tuple
import numpy as np
from PIL import Image, ImageDraw

from ..fonts import resolve_font_path, load_font

_BRANDS = ["NOVEX", "Caldera", "VERTO", "Quillon", "AXION", "Brightmoor",
           "ZephyrCo", "Larkspur", "OBELIX", "Meridian"]
_PALETTES = [
    [(31, 58, 122), (90, 130, 210)],
    [(150, 30, 40), (220, 110, 90)],
    [(20, 110, 90), (90, 190, 150)],
    [(60, 50, 110), (150, 120, 200)],
    [(120, 80, 20), (200, 160, 80)],
]


def _bg(w: int, h: int, color=(255, 255, 255)) -> Image.Image:
    return Image.new("RGB", (max(1, w), max(1, h)), color)


def make_logo(w: int, h: int) -> Image.Image:
    img = _bg(w, h)
    d = ImageDraw.Draw(img)
    pal = random.choice(_PALETTES)
    c1, c2 = pal
    mark = min(h, w // 2)
    pad = max(2, mark // 8)
    shape = random.choice(["circle", "triangle", "square", "hex"])
    box = [pad, pad, pad + mark - 2 * pad, h - pad]
    if shape == "circle":
        d.ellipse(box, fill=c1)
        d.ellipse([box[0] + mark // 4, box[1] + mark // 4,
                   box[2] - mark // 8, box[3] - mark // 8], fill=c2)
    elif shape == "triangle":
        d.polygon([(box[0], box[3]), ((box[0] + box[2]) // 2, box[1]), (box[2], box[3])], fill=c1)
    elif shape == "square":
        d.rectangle(box, fill=c1)
        d.rectangle([box[0] + mark // 5, box[1] + mark // 5, box[2] - mark // 5, box[3] - mark // 5], fill=c2)
    else:
        cx, cy, r = (box[0] + box[2]) // 2, h // 2, (box[2] - box[0]) // 2
        pts = [(cx + r * np.cos(a), cy + r * np.sin(a))
               for a in np.linspace(0, 2 * np.pi, 7)[:-1]]
        d.polygon(pts, fill=c1)
    # brand word
    word = random.choice(_BRANDS)
    fp = resolve_font_path(serif=False, bold=True)
    fsize = max(8, int(h * 0.5))
    font = load_font(fp, fsize)
    tx = pad + mark
    if tx < w - 4:
        d.text((tx, h // 2 - fsize // 2), word, font=font, fill=c1)
    return img


def _abstract(w: int, h: int) -> Image.Image:
    arr = np.zeros((h, w, 3), np.uint8)
    pal = random.choice(_PALETTES)
    # vertical gradient
    top = np.array(pal[1], np.float32)
    bot = np.array(pal[0], np.float32)
    for y in range(h):
        t = y / max(1, h - 1)
        arr[y, :] = (top * (1 - t) + bot * t).astype(np.uint8)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img, "RGBA")
    for _ in range(random.randint(4, 9)):
        x0, y0 = random.randint(0, w), random.randint(0, h)
        x1, y1 = random.randint(0, w), random.randint(0, h)
        col = tuple(random.randint(60, 240) for _ in range(3)) + (random.randint(60, 160),)
        if random.random() < 0.5:
            d.ellipse([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=col)
        else:
            d.line([x0, y0, x1, y1], fill=col, width=random.randint(2, max(3, h // 30)))
    return img


def _chart(w: int, h: int) -> Image.Image:
    img = _bg(w, h, (250, 250, 250))
    d = ImageDraw.Draw(img)
    pal = random.choice(_PALETTES)
    m = max(6, h // 12)
    d.line([m, h - m, w - m, h - m], fill=(80, 80, 80), width=2)   # x axis
    d.line([m, m, m, h - m], fill=(80, 80, 80), width=2)           # y axis
    n = random.randint(4, 8)
    bw = (w - 2 * m) / (n * 1.5)
    for i in range(n):
        bh = random.randint(int((h - 2 * m) * 0.2), int(h - 2 * m))
        x0 = m + i * 1.5 * bw + bw * 0.25
        d.rectangle([x0, h - m - bh, x0 + bw, h - m], fill=pal[0])
    return img


def make_figure(w: int, h: int, category: str = "figure") -> Image.Image:
    if category == "chart":
        return _chart(w, h)
    if category == "photo":
        return _abstract(w, h)
    return _abstract(w, h) if random.random() < 0.5 else _chart(w, h)
