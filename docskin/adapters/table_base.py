"""Table structure adapter contract.

A table backend turns a rectified page image into a list of `TableStructure`
objects: the table region plus its row/column boxes and a reconstructed cell
grid (with header flags and spanning-cell merges). Tesseract-grade backends
tomorrow, Table Transformer today — the pipeline depends only on this interface.

All boxes are (x, y, w, h) in rectified-page pixel space (same as the IDR).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np

BBox = Tuple[float, float, float, float]


@dataclass
class Cell:
    bbox: BBox
    row_index: int
    col_index: int
    row_span: int = 1
    col_span: int = 1
    is_header: bool = False


@dataclass
class TableStructure:
    bbox: BBox                              # the table region, page space
    score: float = 1.0
    rows: List[BBox] = field(default_factory=list)
    cols: List[BBox] = field(default_factory=list)
    cells: List[Cell] = field(default_factory=list)


class TableAdapter:
    name = "base"

    def detect(self, page_bgr: np.ndarray) -> List[TableStructure]:
        raise NotImplementedError
