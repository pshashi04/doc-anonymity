"""Tesseract OCR backend (apt package, no gated downloads).

Good enough to drive a fully runnable Phase 1. Replace with a stronger adapter
(Surya / PaddleOCR / DocLayout) in Phase 2 without touching the pipeline.
"""
from __future__ import annotations

from typing import List
import numpy as np
import cv2

from .ocr_base import OCRAdapter, OCRWord


class TesseractOCR(OCRAdapter):
    name = "tesseract"

    def __init__(self, min_conf: float = 30.0):
        import pytesseract  # noqa: F401  (fail fast if missing)
        self.min_conf = min_conf

    def recognize(self, page_bgr: np.ndarray) -> List[OCRWord]:
        import pytesseract
        from pytesseract import Output
        gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
        data = pytesseract.image_to_data(gray, output_type=Output.DICT)
        words: List[OCRWord] = []
        n = len(data["text"])
        for i in range(n):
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
            words.append(OCRWord(
                text=text,
                bbox=(float(x), float(y), float(w), float(h)),
                confidence=conf,
                line_key=(data["block_num"][i], data["par_num"][i], data["line_num"][i]),
                word_idx=data["word_num"][i],
            ))
        return words
