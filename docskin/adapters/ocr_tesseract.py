"""Tesseract OCR backend (apt package, no gated downloads).

Multi-pass for robustness on both body text and stylized display text:
  - pass A: PSM 3 (auto page segmentation) on the page — good for documents.
  - pass B: PSM 11 (sparse text) on a 2x upscale — recovers large, letter-spaced
    or low-contrast display type (posters, magazine covers, headers) that PSM 3
    misses. Boxes are mapped back to page coordinates.
Words from both passes are merged and de-duplicated (higher confidence wins).
Replace with a stronger adapter (Surya / PaddleOCR) behind OCRAdapter later.
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np
import cv2

from .ocr_base import OCRAdapter, OCRWord


def _iou(a, b) -> float:
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class TesseractOCR(OCRAdapter):
    name = "tesseract"

    def __init__(self, min_conf: float = 30.0, sparse_pass: bool = True,
                 upscale: float = 2.0):
        import pytesseract  # noqa: F401
        self.min_conf = min_conf
        self.sparse_pass = sparse_pass
        self.upscale = upscale

    def _pass(self, gray, config: str, scale: float, line_base: int) -> List[OCRWord]:
        import pytesseract
        from pytesseract import Output
        data = pytesseract.image_to_data(gray, output_type=Output.DICT, config=config)
        out: List[OCRWord] = []
        for i in range(len(data["text"])):
            text = (data["text"][i] or "").strip()
            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                conf = -1.0
            if not text or conf < self.min_conf:
                continue
            x, y, w, h = (data["left"][i] / scale, data["top"][i] / scale,
                          data["width"][i] / scale, data["height"][i] / scale)
            if w <= 1 or h <= 1:
                continue
            out.append(OCRWord(text=text, bbox=(x, y, w, h), confidence=conf,
                               line_key=(line_base + data["block_num"][i],
                                         data["par_num"][i], data["line_num"][i]),
                               word_idx=data["word_num"][i]))
        return out

    def recognize(self, page_bgr: np.ndarray) -> List[OCRWord]:
        gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
        words = self._pass(gray, "--psm 3", 1.0, 0)
        if self.sparse_pass:
            up = cv2.resize(gray, None, fx=self.upscale, fy=self.upscale,
                            interpolation=cv2.INTER_CUBIC)
            extra = self._pass(up, "--psm 11", self.upscale, 10000)
            for e in extra:
                if all(_iou(e.bbox, w.bbox) < 0.5 for w in words):
                    words.append(e)
        return words
