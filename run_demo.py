"""Run the docskin Phase 1/2 pipeline on a user-provided document image.

Usage:
    python run_demo.py path/to/your_document.(jpg|png) [-o OUTPUT_DIR]

The input may be a tight crop or a document photographed in a scene.
Outputs (in OUTPUT_DIR, default ./out):
    <id>_synthetic.png          clean rectified re-skinned page (training image)
    <id>_synthetic_scene.png    re-skinned page composited back into the scene
    <id>_labels_coco.json       per-element ground-truth boxes
    <id>_idr.json               full IDR, scrubbed of all original content
    assets/                     generated synthetic logo/figure images
"""
from __future__ import annotations

import argparse
import os
import sys

from docskin.pipeline import Pipeline
from docskin.config import Config


def main() -> int:
    ap = argparse.ArgumentParser(description="docskin — layout-preserving document anonymiser")
    ap.add_argument("input", help="path to an input document image (jpg/png)")
    ap.add_argument("-o", "--out", default="out", help="output directory (default: ./out)")
    ap.add_argument("--no-degrade", action="store_true", help="skip scan-like degradation")
    ap.add_argument("--no-verify", action="store_true", help="skip the privacy gate")
    ap.add_argument("--no-scene", action="store_true", help="skip re-compositing into the scene")
    ap.add_argument("--no-tables", action="store_true", help="disable table structure recognition")
    ap.add_argument("--no-figures", action="store_true", help="disable figure/logo replacement")
    ap.add_argument("--images", default=None, metavar="DIR",
                    help="folder of replacement images for figures/logos "
                         "(optional subfolders: logos/ figures/ photos/); "
                         "falls back to procedural art if omitted")
    ap.add_argument("--robust-ocr", action="store_true",
                    help="multi-pass OCR for stylized/low-contrast/sparse text (slower)")
    ap.add_argument("--table-backend", default="composite",
                    choices=["composite", "lines", "whitespace", "tatr"],
                    help="table detector backend (default: composite = ruled + borderless)")
    args = ap.parse_args()

    if not os.path.isfile(args.input):
        print(f"error: input image not found: {args.input}", file=sys.stderr)
        return 2

    cfg = Config(
        degrade=not args.no_degrade,
        verify=not args.no_verify,
        write_scene_output=not args.no_scene,
        detect_tables=not args.no_tables,
        detect_figures=not args.no_figures,
        table_backend=args.table_backend,
        robust_ocr=args.robust_ocr,
        replacement_dir=args.images,
    )
    res = Pipeline(config=cfg).run(args.input, args.out)

    if res.verify_report:
        print(res.verify_report.summary())
        if res.verify_report.leaked_tokens:
            print("  leaked tokens:", res.verify_report.leaked_tokens[:20])
    if res.dropped:
        print("DROPPED: failed the privacy gate after retries — no shippable output written.")
        return 1
    print("done. outputs in:", os.path.abspath(res.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
