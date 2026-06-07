"""Composite table detector.

Runs the high-precision ruled-line detector first, then the borderless
whitespace detector, and keeps borderless tables only where they do not overlap
an already-found ruled table. Best coverage across both table styles.
"""
from __future__ import annotations

from typing import List
import numpy as np

from .table_base import TableAdapter, TableRegion
from .table_lines import LineTableDetector
from .table_whitespace import WhitespaceTableDetector


def _overlap(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    return inter / max(1.0, aw * ah)


class CompositeTableDetector(TableAdapter):
    name = "composite"

    def __init__(self, line: LineTableDetector = None,
                 whitespace: WhitespaceTableDetector = None):
        self.line = line or LineTableDetector()
        self.whitespace = whitespace or WhitespaceTableDetector()

    def detect(self, page_bgr: np.ndarray, words=None) -> List[TableRegion]:
        ruled = self.line.detect(page_bgr, words)
        out: List[TableRegion] = list(ruled)
        for t in self.whitespace.detect(page_bgr, words):
            if all(_overlap(t.bbox, r.bbox) < 0.3 for r in ruled):
                out.append(t)
        return out
