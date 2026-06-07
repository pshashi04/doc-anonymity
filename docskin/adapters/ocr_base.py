"""OCR adapter contract.

Every analysis backend (Tesseract today; Surya / PaddleOCR / a layout model
tomorrow) implements `OCRAdapter.recognize` and returns the same word records.
The pipeline depends only on this interface, never on a concrete engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class OCRWord:
    text: str
    bbox: Tuple[float, float, float, float]  # x, y, w, h in page (rectified) space
    confidence: float
    line_key: Tuple[int, int, int]           # (block, par, line) for grouping
    word_idx: int


class OCRAdapter:
    name = "base"

    def recognize(self, page_bgr: np.ndarray) -> List[OCRWord]:
        raise NotImplementedError
