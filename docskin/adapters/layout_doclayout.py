"""DocLayout-YOLO adapter — model-first figure/logo detection.

Uses opendatalab's DocLayout-YOLO (YOLO-v10 backbone) checkpoint
`juliozhao/DocLayout-YOLO-DocStructBench`. Its `figure` class is the source
region for logo/figure replacement (logo vs figure is decided downstream in
stages/structure.py). Lazy-imports the model with an actionable error.
"""
from __future__ import annotations

from typing import List
import numpy as np

from .layout_base import LayoutAdapter, LayoutRegion

_REPO = "juliozhao/DocLayout-YOLO-DocStructBench"
_WEIGHTS = "doclayout_yolo_docstructbench_imgsz1024.pt"


class DocLayoutYOLOAdapter(LayoutAdapter):
    name = "doclayout-yolo"

    def __init__(self, repo: str = _REPO, weights: str = _WEIGHTS,
                 device: str = "auto", conf: float = 0.25, imgsz: int = 1024):
        self.repo = repo
        self.weights = weights
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self._model = None

    def _ensure(self):
        if self._model is not None:
            return
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from doclayout_yolo import YOLOv10
        except Exception as e:  # pragma: no cover - exercised only on model env
            raise RuntimeError(
                "DocLayoutYOLOAdapter needs doclayout-yolo + huggingface_hub + torch.\n"
                "  pip install doclayout-yolo huggingface_hub torch\n"
                f"(import failed: {e})"
            )
        dev = self.device
        if dev == "auto":
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        path = hf_hub_download(repo_id=self.repo, filename=self.weights)
        self._model = YOLOv10(path)
        self._dev = dev

    def detect(self, page_bgr: np.ndarray) -> List[LayoutRegion]:
        self._ensure()
        # doclayout_yolo accepts a BGR ndarray directly (ultralytics-style).
        results = self._model.predict(page_bgr, imgsz=self.imgsz, conf=self.conf,
                                      device=self._dev, verbose=False)
        regions: List[LayoutRegion] = []
        for res in results:
            names = res.names
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for b in boxes:
                cls_id = int(b.cls[0])
                label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) \
                    else names[cls_id]
                x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
                regions.append(LayoutRegion(
                    label=str(label).lower().replace("_", " "),
                    bbox=(x0, y0, x1 - x0, y1 - y0),
                    score=float(b.conf[0])))
        return regions
