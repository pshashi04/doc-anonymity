"""Table Transformer (TATR) adapter — model-first table structure recognition.

Two PubTables-1M DETR models from Microsoft:
  - detection (`microsoft/table-transformer-detection`) finds table regions,
  - structure (`microsoft/table-transformer-structure-recognition`) finds rows,
    columns, column headers and spanning cells inside each table crop.

We reconstruct the cell grid as row∩column intersections, flag header rows, and
merge spanning cells. Lazy-imports torch/transformers with an actionable error.
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np
import cv2

from .table_base import TableAdapter, TableStructure, Cell, BBox

_PAD = 12  # padding around a table crop (TATR is sensitive to tight crops)


def _xyxy_to_xywh(b) -> BBox:
    x0, y0, x1, y1 = b
    return (float(x0), float(y0), float(x1 - x0), float(y1 - y0))


def _intersect(a: Tuple[float, float, float, float],
               b: Tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


class TableTransformerAdapter(TableAdapter):
    name = "table-transformer"

    def __init__(self,
                 detect_model: str = "microsoft/table-transformer-detection",
                 struct_model: str = "microsoft/table-transformer-structure-recognition",
                 device: str = "auto", detect_conf: float = 0.6,
                 struct_conf: float = 0.5):
        self.detect_model = detect_model
        self.struct_model = struct_model
        self.device = device
        self.detect_conf = detect_conf
        self.struct_conf = struct_conf
        self._ready = False

    def _ensure(self):
        if self._ready:
            return
        try:
            import torch
            from transformers import AutoImageProcessor, TableTransformerForObjectDetection
        except Exception as e:  # pragma: no cover - exercised only on model env
            raise RuntimeError(
                "TableTransformerAdapter needs torch + transformers + timm. Install:\n"
                "  pip install torch transformers timm\n"
                f"(import failed: {e})"
            )
        dev = self.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch = torch
        self._dev = dev
        self._det_proc = AutoImageProcessor.from_pretrained(self.detect_model)
        self._det = TableTransformerForObjectDetection.from_pretrained(self.detect_model).to(dev).eval()
        self._str_proc = AutoImageProcessor.from_pretrained(self.struct_model)
        self._str = TableTransformerForObjectDetection.from_pretrained(self.struct_model).to(dev).eval()
        self._ready = True

    def _run(self, model, proc, image_rgb: np.ndarray, conf: float):
        from PIL import Image
        pil = Image.fromarray(image_rgb)
        inputs = proc(images=pil, return_tensors="pt").to(self._dev)
        with self._torch.no_grad():
            outputs = model(**inputs)
        target = self._torch.tensor([pil.size[::-1]])  # (h, w)
        res = proc.post_process_object_detection(outputs, threshold=conf,
                                                 target_sizes=target)[0]
        id2label = model.config.id2label
        items = []
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
            items.append((id2label[int(label)], float(score),
                          [float(v) for v in box.tolist()]))
        return items

    def detect(self, page_bgr: np.ndarray) -> List[TableStructure]:
        self._ensure()
        rgb = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        tables = [it for it in self._run(self._det, self._det_proc, rgb, self.detect_conf)
                  if it[0] == "table"]
        out: List[TableStructure] = []
        for _, score, box in tables:
            x0, y0, x1, y1 = box
            cx0, cy0 = max(0, int(x0 - _PAD)), max(0, int(y0 - _PAD))
            cx1, cy1 = min(W, int(x1 + _PAD)), min(H, int(y1 + _PAD))
            crop = rgb[cy0:cy1, cx0:cx1]
            if crop.size == 0:
                continue
            objs = self._run(self._str, self._str_proc, crop, self.struct_conf)
            # Shift structure boxes from crop space back to page space.
            def shift(b):
                return [b[0] + cx0, b[1] + cy0, b[2] + cx0, b[3] + cy0]
            rows = sorted([shift(b) for lbl, s, b in objs if lbl == "table row"],
                          key=lambda b: b[1])
            cols = sorted([shift(b) for lbl, s, b in objs if lbl == "table column"],
                          key=lambda b: b[0])
            headers = [shift(b) for lbl, s, b in objs
                       if lbl in ("table column header", "table projected row header")]
            spans = [shift(b) for lbl, s, b in objs if lbl == "table spanning cell"]
            ts = self._build_structure((x0, y0, x1, y1), score, rows, cols,
                                       headers, spans)
            if ts.cells:
                out.append(ts)
        return out

    def _build_structure(self, table_xyxy, score, rows, cols, headers, spans
                          ) -> TableStructure:
        cells: List[Cell] = []
        # Grid cells = row ∩ column intersections.
        for ri, r in enumerate(rows):
            for ci, c in enumerate(cols):
                x0 = max(r[0], c[0]); y0 = max(r[1], c[1])
                x1 = min(r[2], c[2]); y1 = min(r[3], c[3])
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                is_hdr = any(_intersect((x0, y0, x1, y1), tuple(h)) >
                             0.5 * (x1 - x0) * (y1 - y0) for h in headers)
                cells.append(Cell(bbox=_xyxy_to_xywh((x0, y0, x1, y1)),
                                  row_index=ri, col_index=ci, is_header=is_hdr))
        cells = self._apply_spans(cells, spans)
        return TableStructure(
            bbox=_xyxy_to_xywh(table_xyxy), score=score,
            rows=[_xyxy_to_xywh(r) for r in rows],
            cols=[_xyxy_to_xywh(c) for c in cols], cells=cells)

    def _apply_spans(self, cells: List[Cell], spans) -> List[Cell]:
        """Merge grid cells covered by a spanning-cell box into one Cell."""
        for sp in spans:
            sp_xyxy = (sp[0], sp[1], sp[2], sp[3])
            covered = []
            for cell in cells:
                x, y, w, h = cell.bbox
                ca = max(1.0, w * h)
                if _intersect(sp_xyxy, (x, y, x + w, y + h)) > 0.5 * ca:
                    covered.append(cell)
            if len(covered) <= 1:
                continue
            rows_i = sorted({c.row_index for c in covered})
            cols_i = sorted({c.col_index for c in covered})
            xs0 = min(c.bbox[0] for c in covered)
            ys0 = min(c.bbox[1] for c in covered)
            xs1 = max(c.bbox[0] + c.bbox[2] for c in covered)
            ys1 = max(c.bbox[1] + c.bbox[3] for c in covered)
            merged = Cell(bbox=(xs0, ys0, xs1 - xs0, ys1 - ys0),
                          row_index=rows_i[0], col_index=cols_i[0],
                          row_span=len(rows_i), col_span=len(cols_i),
                          is_header=any(c.is_header for c in covered))
            cells = [c for c in cells if c not in covered]
            cells.append(merged)
        return cells
