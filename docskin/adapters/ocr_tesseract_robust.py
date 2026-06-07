"""Robust multi-pass Tesseract OCR.

Plain Tesseract misses stylized / low-contrast / sparse cover text. This adapter
trades speed for recall:
  - upscales small images (display type needs resolution),
  - runs several channel/contrast variants (gray, inverted, saturation, Otsu)
    so light-on-dark and colour-on-colour text are both reachable,
  - runs multiple page-segmentation modes (block + sparse),
  - unions all detections and de-duplicates by IoU (keeping higher confidence),
  - rebuilds line grouping geometrically (engine-independent).

Same OCRAdapter contract, so it is a drop-in for the default Tesseract backend.
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np
import cv2

from .ocr_base import OCRAdapter, OCRWord


def _variants(bgr: np.ndarray) -> List[np.ndarray]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return [
        gray,
        255 - gray,                                   # light text on dark
        cv2.normalize(sat, None, 0, 255, cv2.NORM_MINMAX),  # colour-on-colour
        otsu,
        255 - otsu,
    ]


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class RobustTesseractOCR(OCRAdapter):
    name = "tesseract-robust"

    def __init__(self, min_conf: float = 25.0, upscale_min_dim: int = 1100,
                 upscale_trigger: int = 700, psms: Tuple[int, ...] = (3, 11)):
        import pytesseract  # noqa: F401
        self.min_conf = min_conf
        self.upscale_min_dim = upscale_min_dim
        self.upscale_trigger = upscale_trigger
        self.psms = psms

    def recognize(self, page_bgr: np.ndarray) -> List[OCRWord]:
        import pytesseract
        from pytesseract import Output
        H, W = page_bgr.shape[:2]
        scale = 1.0
        img = page_bgr
        if min(H, W) < self.upscale_trigger:
            scale = self.upscale_min_dim / float(min(H, W))
            img = cv2.resize(page_bgr, (int(W * scale), int(H * scale)),
                             interpolation=cv2.INTER_CUBIC)

        raw: List[Tuple[str, Tuple[float, float, float, float], float]] = []
        for v in _variants(img):
            for psm in self.psms:
                cfg = f"--psm {psm}"
                try:
                    data = pytesseract.image_to_data(v, config=cfg, output_type=Output.DICT)
                except Exception:
                    continue
                for i in range(len(data["text"])):
                    text = (data["text"][i] or "").strip()
                    try:
                        conf = float(data["conf"][i])
                    except (ValueError, TypeError):
                        conf = -1.0
                    if not text or conf < self.min_conf:
                        continue
                    x, y, w, h = (data["left"][i], data["top"][i],
                                  data["width"][i], data["height"][i])
                    if w <= 1 or h <= 1:
                        continue
                    raw.append((text, (x / scale, y / scale, w / scale, h / scale), conf))

        # de-duplicate by IoU, keeping higher confidence
        raw.sort(key=lambda r: r[2], reverse=True)
        kept: List[Tuple[str, Tuple[float, float, float, float], float]] = []
        for text, box, conf in raw:
            if any(_iou(box, k[1]) > 0.5 for k in kept):
                continue
            kept.append((text, box, conf))

        # geometric line grouping
        kept.sort(key=lambda r: (r[1][1] + r[1][3] / 2.0))
        heights = [b[3] for _, b, _ in kept]
        mh = float(np.median(heights)) if heights else 12.0
        lines: List[List] = []
        for rec in kept:
            yc = rec[1][1] + rec[1][3] / 2.0
            if lines and abs((lines[-1][0][1][1] + lines[-1][0][1][3] / 2.0) - yc) <= 0.6 * mh:
                lines[-1].append(rec)
            else:
                lines.append([rec])

        words: List[OCRWord] = []
        for li, line in enumerate(lines):
            line.sort(key=lambda r: r[1][0])
            for wi, (text, box, conf) in enumerate(line):
                words.append(OCRWord(text=text, bbox=box, confidence=conf,
                                     line_key=(0, 0, li), word_idx=wi))
        return words
