"""Classical line-based table structure recognition.

Pipeline: extract long thin horizontal/vertical *rules* via morphology, discard
fat components (chart bars, filled blocks) and short fragments (text), then form
the grid and reconstruct cells between consecutive lines. A region qualifies as
a table only if it has a genuine >=2x2 lattice. Borderless tables need a learned
backend behind the same TableAdapter API.
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np
import cv2

from .table_base import TableAdapter, TableRegion, TableCell


def _thin_lines(mask: np.ndarray, axis: str, max_thick: int = 6) -> np.ndarray:
    """Keep only thin line components (drops chart bars / solid blocks)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        thick = h if axis == "h" else w
        long_ = w if axis == "h" else h
        if thick <= max_thick and long_ >= 3 * max_thick:
            out[y:y + h, x:x + w][_relabel(mask[y:y + h, x:x + w])] = 255
    return out


def _relabel(sub: np.ndarray) -> np.ndarray:
    return sub > 0


def _cluster(positions: np.ndarray, gap: int) -> List[float]:
    if positions.size == 0:
        return []
    positions = np.sort(positions)
    groups = [[positions[0]]]
    for p in positions[1:]:
        if p - groups[-1][-1] <= gap:
            groups[-1].append(p)
        else:
            groups.append([p])
    return [float(np.mean(g)) for g in groups]


class LineTableDetector(TableAdapter):
    name = "line-morphology"

    def __init__(self, min_rows: int = 2, min_cols: int = 2,
                 min_area_frac: float = 0.01):
        self.min_rows = min_rows
        self.min_cols = min_cols
        self.min_area_frac = min_area_frac

    def detect(self, page_bgr: np.ndarray, words=None) -> List[TableRegion]:
        H, W = page_bgr.shape[:2]
        gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 15, -2)

        # long thin rules only: big kernel so text cannot bridge into a line
        h_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, W // 25), 1))
        horiz = _thin_lines(cv2.dilate(cv2.erode(bw, h_k), h_k), axis="h")
        v_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, H // 25)))
        vert = _thin_lines(cv2.dilate(cv2.erode(bw, v_k), v_k), axis="v")

        # Drop any page-edge frame (a dewarp/scan artifact) so it doesn't merge
        # all ruled regions into one page-spanning component.
        m = max(2, int(0.02 * min(H, W)))
        for arr in (horiz, vert):
            arr[:m] = 0; arr[-m:] = 0; arr[:, :m] = 0; arr[:, -m:] = 0

        grid = cv2.add(horiz, vert)
        # small close to bond intersections, then component = one ruled region
        grid_c = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(grid_c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions: List[TableRegion] = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < self.min_area_frac * H * W:
                continue
            sub_h = horiz[y:y + h, x:x + w]
            sub_v = vert[y:y + h, x:x + w]
            row_idx = np.where(sub_h.sum(axis=1) / 255.0 > 0.5 * w)[0]
            col_idx = np.where(sub_v.sum(axis=0) / 255.0 > 0.5 * h)[0]
            rows = [y + r for r in _cluster(row_idx, gap=max(4, h // 50))]
            cols = [x + cc for cc in _cluster(col_idx, gap=max(4, w // 50))]
            if len(rows) < self.min_rows + 1 or len(cols) < self.min_cols + 1:
                continue

            cells: List[TableCell] = []
            for ri in range(len(rows) - 1):
                for ci in range(len(cols) - 1):
                    cw = cols[ci + 1] - cols[ci]
                    ch = rows[ri + 1] - rows[ri]
                    if cw < 4 or ch < 4:
                        continue
                    cells.append(TableCell(row=ri, col=ci,
                                           bbox=(cols[ci], rows[ri], cw, ch),
                                           is_header=(ri == 0)))
            if not cells:
                continue
            bbox = (min(cols), min(rows), max(cols) - min(cols), max(rows) - min(rows))
            regions.append(TableRegion(bbox=bbox, row_lines=rows, col_lines=cols, cells=cells))
        return regions
