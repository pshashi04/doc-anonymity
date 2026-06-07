"""Borderless table structure recognition (no ruling lines).

Recovers structure from the spatial layout of OCR words — the principle behind
Camelot's "stream" mode and classic whitespace-density analysis:

  1. Group words into text rows by vertical position.
  2. Segment rows into blocks separated by large vertical whitespace.
  3. For each block, build a horizontal occupancy profile and find the interior
     vertical whitespace "gutters" that persist across rows -> column separators.
  4. Accept a block as a table only with enough rows/columns, a high cell
     fill-ratio, and a tabular signature (>=3 columns, or a numeric column) so
     ordinary multi-column prose is not misread as a table.
  5. Emit virtual row/column lines + cells; marked borderless so synthesis does
     not draw a grid that was never there.

Quality-tuned and fully runnable on classical OCR; for the hardest cases a
learned backend (Table-Transformer) plugs in behind the same TableAdapter API.
"""
from __future__ import annotations

import re
from typing import List, Dict, Optional
import numpy as np

from .table_base import TableAdapter, TableRegion, TableCell

_NUM = re.compile(r"^[\$£€]?\s?\d[\d,]*(\.\d+)?%?$")


def _median_height(words) -> float:
    hs = [w.bbox[3] for w in words]
    return float(np.median(hs)) if hs else 12.0


def _group_rows(words, y_tol: float) -> List[dict]:
    rows: List[dict] = []
    for w in sorted(words, key=lambda w: w.bbox[1] + w.bbox[3] / 2.0):
        yc = w.bbox[1] + w.bbox[3] / 2.0
        placed = False
        for r in rows:
            if abs(r["yc"] - yc) <= y_tol:
                r["words"].append(w)
                r["yc"] = (r["yc"] * r["n"] + yc) / (r["n"] + 1)
                r["n"] += 1
                placed = True
                break
        if not placed:
            rows.append({"yc": yc, "n": 1, "words": [w]})
    rows.sort(key=lambda r: r["yc"])
    for r in rows:
        r["words"].sort(key=lambda w: w.bbox[0])
        r["top"] = min(w.bbox[1] for w in r["words"])
        r["bot"] = max(w.bbox[1] + w.bbox[3] for w in r["words"])
        r["left"] = min(w.bbox[0] for w in r["words"])
        r["right"] = max(w.bbox[0] + w.bbox[2] for w in r["words"])
    return rows


def _segment_blocks(rows: List[dict], gap_v: float, min_rows: int) -> List[List[dict]]:
    blocks: List[List[dict]] = []
    cur: List[dict] = []
    for r in rows:
        if cur and (r["top"] - cur[-1]["bot"]) > gap_v:
            if len(cur) >= min_rows:
                blocks.append(cur)
            cur = []
        cur.append(r)
    if len(cur) >= min_rows:
        blocks.append(cur)
    return blocks


def _gutters(block: List[dict], x0: int, x1: int, min_gut: int, occ_floor: int) -> List[float]:
    width = x1 - x0 + 1
    if width <= 2:
        return []
    occ = np.zeros(width, dtype=np.int32)
    for r in block:
        for w in r["words"]:
            a = int(round(w.bbox[0])) - x0
            b = int(round(w.bbox[0] + w.bbox[2])) - x0
            occ[max(0, a):max(0, min(width, b))] += 1
    empty = occ <= occ_floor
    seps: List[float] = []
    i = 0
    while i < width:
        if empty[i]:
            j = i
            while j < width and empty[j]:
                j += 1
            # interior gutter only (not touching block's left/right margin)
            if i > 0 and j < width and (j - i) >= min_gut:
                seps.append(x0 + (i + j) / 2.0)
            i = j
        else:
            i += 1
    return seps


class WhitespaceTableDetector(TableAdapter):
    name = "whitespace"

    def __init__(self, min_rows: int = 3, min_cols: int = 2,
                 min_fill: float = 0.6):
        self.min_rows = min_rows
        self.min_cols = min_cols
        self.min_fill = min_fill

    def detect(self, page_bgr: np.ndarray, words=None) -> List[TableRegion]:
        if not words:
            return []
        mh = _median_height(words)
        rows = _group_rows(words, y_tol=0.6 * mh)
        if len(rows) < self.min_rows:
            return []
        blocks = _segment_blocks(rows, gap_v=1.8 * mh, min_rows=self.min_rows)

        regions: List[TableRegion] = []
        for block in blocks:
            x0 = int(min(r["left"] for r in block))
            x1 = int(max(r["right"] for r in block))
            seps = _gutters(block, x0, x1,
                            min_gut=int(max(10, 0.9 * mh)),
                            occ_floor=int(0.12 * len(block)))
            if len(seps) < self.min_cols - 1:
                continue
            col_edges = [float(x0)] + sorted(seps) + [float(x1)]
            n_cols = len(col_edges) - 1

            # assign words to (row, col); build cells
            cells: List[TableCell] = []
            filled = 0
            numeric_per_col = [0] * n_cols
            count_per_col = [0] * n_cols
            for ri, r in enumerate(block):
                if ri == 0:
                    row_top = r["top"]
                else:
                    row_top = (block[ri - 1]["bot"] + r["top"]) / 2.0
                if ri == len(block) - 1:
                    row_bot = r["bot"]
                else:
                    row_bot = (r["bot"] + block[ri + 1]["top"]) / 2.0
                for ci in range(n_cols):
                    cl, cr = col_edges[ci], col_edges[ci + 1]
                    cw = [w for w in r["words"]
                          if cl <= (w.bbox[0] + w.bbox[2] / 2.0) < cr]
                    if cw:
                        filled += 1
                        count_per_col[ci] += 1
                        txt = " ".join(w.text for w in cw)
                        if _NUM.match(txt.strip()):
                            numeric_per_col[ci] += 1
                    cells.append(TableCell(row=ri, col=ci,
                                           bbox=(cl, row_top, cr - cl, row_bot - row_top),
                                           is_header=(ri == 0)))

            total = max(1, len(block) * n_cols)
            fill = filled / total
            if fill < self.min_fill:
                continue
            # tabular signature: >=3 cols, or a strongly numeric column
            has_numeric_col = any(
                count_per_col[c] >= 2 and numeric_per_col[c] / max(1, count_per_col[c]) >= 0.6
                for c in range(n_cols))
            if not (n_cols >= 3 or has_numeric_col):
                continue

            row_tops = [c.bbox[1] for c in cells if c.col == 0]
            row_lines = sorted(set(row_tops + [block[-1]["bot"]]))
            bbox = (float(x0), float(block[0]["top"]),
                    float(x1 - x0), float(block[-1]["bot"] - block[0]["top"]))
            regions.append(TableRegion(bbox=bbox, row_lines=row_lines,
                                       col_lines=col_edges, cells=cells,
                                       borderless=True))
        return regions
