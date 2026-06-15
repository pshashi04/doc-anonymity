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
from .adapters.layout_base import LayoutAdapter
from .generators.figure_gen import FigureSynth, make_figure_synth
from .stages import ingest, detect_doc, analyze, plan, synthesize, composite, degrade, annotate, verify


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
                 layout_adapter: Optional[LayoutAdapter] = None,
                 figure_synth: Optional[FigureSynth] = None,
                 dewarp_adapter=None):
        self.config = config or Config()
        self.ocr = ocr or TesseractOCR(min_conf=self.config.ocr_min_conf)
        # Heavy model adapters are built lazily (only when enabled & needed), so a
        # pipeline with tables/figures off never imports torch/transformers.
        self._table_adapter = table_adapter
        self._layout_adapter = layout_adapter
        self._figure_synth = figure_synth
        # Optional learned page-segmentation / dewarp model (default: classical).
        self._dewarp_adapter = dewarp_adapter

    # --- lazy adapter builders ---------------------------------------------- #
    def _tables(self) -> Optional[TableAdapter]:
        if not self.config.tables:
            return None
        if self._table_adapter is None:
            from .adapters.table_tatr import TableTransformerAdapter
            cfg = self.config
            self._table_adapter = TableTransformerAdapter(
                detect_model=cfg.table_detect_model, struct_model=cfg.table_struct_model,
                device=cfg.device, detect_conf=cfg.table_detect_conf,
                struct_conf=cfg.table_struct_conf)
        return self._table_adapter

    def _layout(self) -> Optional[LayoutAdapter]:
        if not (self.config.figures or self.config.logos):
            return None
        if self._layout_adapter is None:
            from .adapters.layout_doclayout import DocLayoutYOLOAdapter
            cfg = self.config
            self._layout_adapter = DocLayoutYOLOAdapter(
                repo=cfg.layout_model, device=cfg.device, conf=cfg.layout_conf)
        return self._layout_adapter

    def _figure(self) -> Optional[FigureSynth]:
        if not self.config.figures:
            return None
        if self._figure_synth is None:
            cfg = self.config
            self._figure_synth = make_figure_synth(
                backend=cfg.figure_backend, model_id=cfg.inpaint_model,
                device=cfg.device, folder=cfg.figure_folder)
        return self._figure_synth

    def run(self, image_path: str, out_dir: str, doc_id: Optional[str] = None) -> Result:
        os.makedirs(out_dir, exist_ok=True)
        cfg = self.config
        doc_id = doc_id or os.path.splitext(os.path.basename(image_path))[0]

        # 1. ingest
        scene = ingest.load_image(image_path)

        # 2. detect + segment + rectify (handles tight crops, planar scenes and
        #    warped/curled pages; keeps the doc mask + transform for compositing)
        det = detect_doc.detect_and_rectify(
            scene, segment=cfg.segment_document, allow_warp=cfg.dewarp_warped,
            curvature_thresh=cfg.dewarp_curvature_thresh,
            dewarp_adapter=self._dewarp_adapter)
        page_bgr = det.page_bgr
        transform = det.transform
        is_scene = det.is_scene

        # 3. analyze -> IDR (text lines + tables + figures/logos)
        doc = analyze.analyze(page_bgr, self.ocr, doc_id,
                              table_adapter=self._tables(),
                              layout_adapter=self._layout(),
                              include_logos=cfg.logos, include_figures=cfg.figures)
        doc.is_scene = is_scene
        doc.scene_quad = ([tuple(p) for p in det.quad.tolist()]
                          if det.quad is not None else None)
        doc.scene_to_page_homography = (transform.H.tolist()
                                        if transform.H is not None else None)
        doc.meta["dewarp"] = {
            "method": transform.kind,
            "is_warped": det.is_warped,
            "page_size": list(transform.page_size) if transform.page_size else None,
        }

        figure_synth = self._figure()

        # 4-5-9. plan -> synthesize -> verify, with reseed-and-retry on leakage.
        reskinned = None
        report = None
        dropped = False
        for attempt in range(max(1, cfg.max_attempts)):
            random.seed(cfg.degrade_seed * 1000 + attempt)
            doc = plan.plan(doc)
            reskinned = synthesize.synthesize(page_bgr, doc, figure_synth=figure_synth,
                                              seed=cfg.degrade_seed * 1000 + attempt)
            if not cfg.verify:
                break
            report = verify.verify(reskinned, doc, self.ocr, cfg.leak_threshold,
                                   original_page_bgr=page_bgr,
                                   trademark_min_hamming=cfg.trademark_phash_min_hamming)
            if report.passed:
                break
        else:
            if cfg.verify and report is not None and not report.passed:
                dropped = True

        # Drop-on-doubt: never ship a document that failed the privacy gate.
        if dropped:
            return Result(doc=doc.scrub(), rectified_output=reskinned,
                          scene_output=None, verify_report=report,
                          out_dir=out_dir, dropped=True)

        # 6. composite back into scene (optional)
        scene_out = None
        if is_scene and cfg.write_scene_output and transform.kind != "identity":
            scene_out = composite.composite(reskinned, scene, transform,
                                            feather_px=cfg.composite_feather_px)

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
