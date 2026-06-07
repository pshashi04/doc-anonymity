"""Table structure adapter contract.

A backend returns TableRegions: bounding box + the recovered grid (row/column
line positions) + per-cell boxes with (row, col) indices. The classical
line-based detector implements this today; a Table-Transformer / UniTable
backend (for borderless tables) drops in behind the same interface in future.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np

BBox = Tuple[float, float, float, float]


@dataclass
class TableCell:
    row: int
    col: int
    bbox: BBox
    is_header: bool = False


@dataclass
class TableRegion:
    bbox: BBox
    row_lines: List[float] = field(default_factory=list)   # y positions
    col_lines: List[float] = field(default_factory=list)   # x positions
    cells: List[TableCell] = field(default_factory=list)
    borderless: bool = False                                # no ruled grid to redraw


class TableAdapter:
    name = "base"

    def detect(self, page_bgr: np.ndarray, words=None) -> List[TableRegion]:
        """`words` is an optional list of OCRWord (text-layout backends use it)."""
        raise NotImplementedError
