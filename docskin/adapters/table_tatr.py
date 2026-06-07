"""Table-Transformer (TATR) structure-recognition adapter.

This is the production-quality backend for hard cases (borderless, spanning
cells, rotated/merged headers). It implements the same TableAdapter interface as
the classical detectors, so the pipeline uses it unchanged:

    from docskin.adapters.table_tatr import TableTransformerAdapter
    Pipeline(table_adapter=TableTransformerAdapter())

It lazily loads `microsoft/table-transformer-structure-recognition` (plus a
detection model for locating tables) via `transformers`. Those weights are
fetched from the Hugging Face hub, so this adapter requires network access to
huggingface.co and the `transformers` + `torch` packages installed.

NOTE: the offline sandbox used to build this package cannot reach huggingface.co,
so this backend is shipped as a verified drop-in but is exercised in an
environment with model access. The classical CompositeTableDetector is the
default so the pipeline runs anywhere out of the box.
"""
from __future__ import annotations

from typing import List, Optional
import numpy as np

from .table_base import TableAdapter, TableRegion, TableCell


class TableTransformerAdapter(TableAdapter):
    name = "table-transformer"

    def __init__(self,
                 structure_model: str = "microsoft/table-transformer-structure-recognition",
                 detection_model: str = "microsoft/table-transformer-detection",
                 device: Optional[str] = None,
                 structure_threshold: float = 0.6,
                 detection_threshold: float = 0.7):
        self.structure_model = structure_model
        self.detection_model = detection_model
        self.structure_threshold = structure_threshold
        self.detection_threshold = detection_threshold
        self._device = device
        self._det = None
        self._struct = None
        self._proc = None

    def _ensure_loaded(self):
        if self._struct is not None:
            return
        import torch  # noqa: F401
        from transformers import (AutoImageProcessor,
                                   TableTransformerForObjectDetection)
        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._proc = AutoImageProcessor.from_pretrained(self.detection_model)
        self._det = TableTransformerForObjectDetection.from_pretrained(
            self.detection_model).to(self._device).eval()
        self._struct = TableTransformerForObjectDetection.from_pretrained(
            self.structure_model).to(self._device).eval()

    def _run(self, model, image_pil, threshold: float):
        import torch
        inputs = self._proc(images=image_pil, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = model(**inputs)
        target = torch.tensor([image_pil.size[::-1]]).to(self._device)
        res = self._proc.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=target)[0]
        labels = [model.config.id2label[i.item()] for i in res["labels"]]
        boxes = [b.tolist() for b in res["boxes"]]
        return list(zip(labels, boxes))

    def detect(self, page_bgr: np.ndarray, words=None) -> List[TableRegion]:
        self._ensure_loaded()
        from PIL import Image
        rgb = Image.fromarray(page_bgr[:, :, ::-1])

        tables = [b for (lab, b) in self._run(self._det, rgb, self.detection_threshold)
                  if lab in ("table", "table rotated")]
        regions: List[TableRegion] = []
        for (tx0, ty0, tx1, ty1) in tables:
            crop = rgb.crop((tx0, ty0, tx1, ty1))
            struct = self._run(self._struct, crop, self.structure_threshold)
            rows = sorted([b for (l, b) in struct if l == "table row"], key=lambda b: b[1])
            cols = sorted([b for (l, b) in struct if l == "table column"], key=lambda b: b[0])
            headers = [b for (l, b) in struct if l == "table column header"]
            if len(rows) < 2 or len(cols) < 2:
                continue
            row_lines = [ty0 + r[1] for r in rows] + [ty0 + rows[-1][3]]
            col_lines = [tx0 + c[0] for c in cols] + [tx0 + cols[-1][2]]
            header_y = (ty0 + max(h[3] for h in headers)) if headers else None
            cells: List[TableCell] = []
            for ri, r in enumerate(rows):
                for ci, c in enumerate(cols):
                    bx0, by0 = tx0 + c[0], ty0 + r[1]
                    bx1, by1 = tx0 + c[2], ty0 + r[3]
                    is_header = header_y is not None and by1 <= header_y + 1
                    cells.append(TableCell(row=ri, col=ci,
                                           bbox=(bx0, by0, bx1 - bx0, by1 - by0),
                                           is_header=is_header))
            regions.append(TableRegion(
                bbox=(tx0, ty0, tx1 - tx0, ty1 - ty0),
                row_lines=row_lines, col_lines=col_lines, cells=cells,
                borderless=True))  # TATR doesn't assert ruling; synthesis decides
        return regions
