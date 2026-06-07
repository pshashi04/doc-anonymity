"""Layout-detection adapter contract (figures / logos / etc.).

A layout backend turns a rectified page into `LayoutRegion`s. Phase 2 uses
DocLayout-YOLO; any detector that yields labelled boxes can implement this.
Boxes are (x, y, w, h) in rectified-page pixel space (same as the IDR).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

BBox = Tuple[float, float, float, float]


@dataclass
class LayoutRegion:
    label: str                 # e.g. "figure", "table", "title", "plain text"
    bbox: BBox
    score: float = 1.0


class LayoutAdapter:
    name = "base"

    def detect(self, page_bgr: np.ndarray) -> List[LayoutRegion]:
        raise NotImplementedError
