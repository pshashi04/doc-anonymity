"""Replacement-image library.

Instead of generating procedural art, draw figure/logo replacements from a
user-supplied folder of safe images (synthetic, royalty-free, or owned). Point
the pipeline at the folder via Config(replacement_dir=...) or `--images DIR`.

Layout (subfolders optional):
    <root>/logos/*        -> used for logo elements
    <root>/figures/*      -> used for figure/chart/illustration elements
    <root>/photos/*       -> used for photo / background illustrations
    <root>/*              -> fallback pool if a category subfolder is absent

Selection picks among the few closest aspect-ratio matches (random within that
shortlist, driven by the pipeline RNG so the verify retry can choose a different
image). Logos are fit "contain" (never cropped); photos/figures "cover" the box.
"""
from __future__ import annotations

import glob
import os
import random
from typing import Dict, List, Optional, Tuple
from PIL import Image

_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
_CATEGORY_DIRS = {
    "logo": ["logos", "logo"],
    "figure": ["figures", "figure", "diagrams"],
    "chart": ["charts", "figures"],
    "illustration": ["illustrations", "photos", "figures"],
    "photo": ["photos", "figures"],
}


def _list_images(folder: str) -> List[str]:
    out: List[str] = []
    for ext in _EXTS:
        out += glob.glob(os.path.join(folder, f"*{ext}"))
        out += glob.glob(os.path.join(folder, f"*{ext.upper()}"))
    return sorted(set(out))


class ImageAssetLibrary:
    def __init__(self, root_dir: str):
        self.root = root_dir
        self._pools: Dict[str, List[str]] = {}
        self._aspects: Dict[str, float] = {}
        self._index()

    def _index(self) -> None:
        # category-specific subfolders
        for cat, names in _CATEGORY_DIRS.items():
            files: List[str] = []
            for n in names:
                d = os.path.join(self.root, n)
                if os.path.isdir(d):
                    files += _list_images(d)
            self._pools[cat] = files
        # generic root pool (images directly under root)
        self._pools["_root"] = _list_images(self.root)

    @property
    def available(self) -> bool:
        return any(self._pools.values())

    def _candidates(self, category: str) -> List[str]:
        pool = self._pools.get(category) or []
        if not pool:
            pool = self._pools.get("_root") or []
        if not pool:
            # last resort: any indexed image
            for v in self._pools.values():
                if v:
                    return v
        return pool

    def _aspect(self, path: str) -> float:
        if path not in self._aspects:
            try:
                with Image.open(path) as im:
                    w, h = im.size
                self._aspects[path] = w / max(1, h)
            except Exception:
                self._aspects[path] = 1.0
        return self._aspects[path]

    def pick(self, category: str, box_w: int, box_h: int,
             rng: Optional[random.Random] = None) -> Optional[Image.Image]:
        rng = rng or random
        cands = self._candidates(category)
        if not cands:
            return None
        target = box_w / max(1, box_h)
        # shortlist by closest aspect ratio, then random within shortlist
        cands = sorted(cands, key=lambda p: abs(self._aspect(p) - target))
        shortlist = cands[:max(1, min(4, len(cands)))]
        path = rng.choice(shortlist)
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            return None
        fit = "contain" if category == "logo" else "cover"
        return _fit(img, box_w, box_h, fit)


def _fit(img: Image.Image, w: int, h: int, mode: str) -> Image.Image:
    w, h = max(1, w), max(1, h)
    iw, ih = img.size
    if mode == "cover":
        scale = max(w / iw, h / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        img = img.resize((nw, nh), Image.LANCZOS)
        left, top = (nw - w) // 2, (nh - h) // 2
        return img.crop((left, top, left + w, top + h))
    # contain: fit inside, pad with the image's border colour
    scale = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = img.resize((nw, nh), Image.LANCZOS)
    bg = resized.getpixel((0, 0))
    canvas = Image.new("RGB", (w, h), bg)
    canvas.paste(resized, ((w - nw) // 2, (h - nh) // 2))
    return canvas
