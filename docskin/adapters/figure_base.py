"""Figure/logo region adapter contract.

A backend returns FigureRegions (bbox + category: logo | figure | chart | photo).
The heuristic detector implements this today; a learned layout/figure model
(DocLayout-YOLO / DiT) drops in behind the same interface later.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

BBox = Tuple[float, float, float, float]


@dataclass
class FigureRegion:
    bbox: BBox
    category: str = "figure"     # logo | figure | chart | photo | illustration
    confidence: float = 1.0
    is_background: bool = False  # large pictorial region; text sits on top of it


class FigureAdapter:
    name = "base"

    def detect(self, page_bgr: np.ndarray, text_boxes: List[BBox],
               table_boxes: List[BBox]) -> List[FigureRegion]:
        raise NotImplementedError
