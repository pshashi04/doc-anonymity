"""Pipeline orchestrator — ties the stages together for image -> synthetic doc."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Optional
import numpy as np
import cv2

from .config import Config
from .idr import Document
from .adapters.ocr_base import OCRAdapter
from .adapters.ocr_tesseract import TesseractOCR
from .adapters.table_base import TableAdapter
from .adapters.table_lines import LineTableDetector
from .adapters.table_whitespace import WhitespaceTableDetector
from .adapters.table_composite import CompositeTableDetector
from .adapters.figure_base import FigureAdapter
from .adapters.figure_heuristic import HeuristicFigureDetector
from .stages import ingest, detect_doc, analyze, plan, synthesize, composite, degrade, annotate, verify


def _make_table_adapter(backend: str) -> Optional[TableAdapter]:
    if backend == "lines":
        return LineTableDetector()
    if backend == "whitespace":
        return WhitespaceTableDetector()
    if backend == "tatr":
        from .adapters.table_tatr import TableTransformerAdapter
        return TableTransformerAdapter()
    return CompositeTableDetector()


@dataclass
class Result:
    doc: Document
    rectified_output: np.ndarray            # clean re-skinned page (training image)
    scene_output: Optional[np.ndarray]      # re-skinned page pasted back into scene
    verify_report: Optional[verify.VerifyReport]
    out_dir: str
    dropped: bool = False            # True if it failed the privacy gate after all retries


class Pipeline:
    def __init__(self, ocr: Optional[OCRAdapter] = None, config: Optional[Config] = None,
                 table_adapter: Optional[TableAdapter] = None,
                 figure_adapter: Optional[FigureAdapter] = None):
        self.config = config or Config()
        if ocr is not None:
            self.ocr = ocr
        elif self.config.robust_ocr:
            from .adapters.ocr_tesseract_robust import RobustTesseractOCR
            self.ocr = RobustTesseractOCR(min_conf=min(self.config.ocr_min_conf, 25.0))
        else:
            self.ocr = TesseractOCR(min_conf=self.config.ocr_min_conf)
        self.table_adapter = table_adapter or (
            _make_table_adapter(self.config.table_backend) if self.config.detect_tables else None)
        self.figure_adapter = figure_adapter or (HeuristicFigureDetector() if self.config.detect_figures else None)
        self.asset_library = None
        if self.config.replacement_dir:
            from .generators.asset_library import ImageAssetLibrary
            lib = ImageAssetLibrary(self.config.replacement_dir)
            self.asset_library = lib if lib.available else None

    def run(self, image_path: str, out_dir: str, doc_id: Optional[str] = None) -> Result:
        os.makedirs(out_dir, exist_ok=True)
        cfg = self.config
        doc_id = doc_id or os.path.splitext(os.path.basename(image_path))[0]

        # 1. ingest
        scene = ingest.load_image(image_path)

        # 2. detect + rectify
        page_bgr, H, quad, is_scene = detect_doc.detect_and_rectify(scene)

        # 3. analyze -> IDR (text + tables + figures/logos)
        doc = analyze.analyze(page_bgr, self.ocr, doc_id,
                              table_adapter=self.table_adapter,
                              figure_adapter=self.figure_adapter)
        doc.is_scene = is_scene
        doc.scene_quad = [tuple(p) for p in quad.tolist()] if quad is not None else None
        doc.scene_to_page_homography = H.tolist() if H is not None else None

        # 4-5-9. plan -> synthesize -> verify, with reseed-and-retry on leakage.
        reskinned = None
        report = None
        dropped = False
        for attempt in range(max(1, cfg.max_attempts)):
            random.seed(cfg.degrade_seed * 1000 + attempt)
            attempt_rng = random.Random(cfg.degrade_seed * 7919 + attempt)
            doc = plan.plan(doc)
            reskinned = synthesize.synthesize(page_bgr, doc,
                                              asset_dir=os.path.join(out_dir, "assets"),
                                              library=self.asset_library,
                                              rng=attempt_rng)
            if not cfg.verify:
                break
            report = verify.verify(reskinned, doc, self.ocr, cfg.leak_threshold,
                                   original_page_bgr=page_bgr,
                                   fig_min_hamming=cfg.fig_min_hamming,
                                   min_coverage=cfg.min_coverage)
            if report.passed or report.review:
                # 'review' (low coverage) won't improve by reseeding -> stop early
                break
        else:
            if cfg.verify and report is not None and not report.passed:
                dropped = True
        if cfg.verify and report is not None and report.review:
            dropped = True

        # Drop-on-doubt: never ship a clean document that failed or needs review.
        if dropped:
            return Result(doc=doc.scrub(), rectified_output=reskinned,
                          scene_output=None, verify_report=report,
                          out_dir=out_dir, dropped=True)

        # 6. composite back into scene (optional)
        scene_out = None
        if is_scene and cfg.write_scene_output and H is not None:
            scene_out = composite.composite(reskinned, scene, H)

        # 7. degrade (applied to whichever images we ship)
        rectified_final = degrade.degrade(reskinned, cfg.degrade, cfg.degrade_seed)
        if scene_out is not None:
            scene_out = degrade.degrade(scene_out, cfg.degrade, cfg.degrade_seed + 1)

        # write images
        rect_name = f"{doc_id}_synthetic.png"
        cv2.imwrite(os.path.join(out_dir, rect_name), rectified_final)
        if scene_out is not None:
            cv2.imwrite(os.path.join(out_dir, f"{doc_id}_synthetic_scene.png"), scene_out)

        # 8. annotate (labels in rectified-page space) + scrub originals
        annotate.save_labels(
            doc,
            coco_path=os.path.join(out_dir, f"{doc_id}_labels_coco.json"),
            idr_path=os.path.join(out_dir, f"{doc_id}_idr.json"),
            image_filename=rect_name,
        )
        doc.scrub()  # belt-and-braces: drop originals from the in-memory object too

        return Result(doc=doc, rectified_output=rectified_final,
                      scene_output=scene_out, verify_report=report,
                      out_dir=out_dir, dropped=False)
