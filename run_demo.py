"""Demo runner — anonymise a real document image you provide.

Usage:
    python run_demo.py path/to/document.jpg
    python run_demo.py                       # prompts for a path
    python run_demo.py doc.png -o out --figure-backend procedural --no-degrade

Runs the full pipeline (tables + figure/logo replacement + privacy/trademark
gate) and writes the synthetic image, COCO + scrubbed IDR labels into the output
directory. The full model path needs torch/transformers/diffusers/doclayout-yolo
and an OCR engine installed (see README); use --figure-backend procedural and the
toggles to run a lighter subset.
"""
from __future__ import annotations

import argparse
import os
import sys

from docskin.pipeline import Pipeline
from docskin.config import Config


def main():
    ap = argparse.ArgumentParser(description="Anonymise a document image (docskin demo).")
    ap.add_argument("image", nargs="?", help="input jpg/png document image")
    ap.add_argument("-o", "--out", default="demo_out", help="output directory")
    ap.add_argument("--no-tables", action="store_true", help="skip table structure recognition")
    ap.add_argument("--no-figures", action="store_true", help="skip figure/logo replacement")
    ap.add_argument("--no-degrade", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--no-scene", action="store_true", help="skip scene re-composite")
    ap.add_argument("--no-segment", action="store_true",
                    help="skip document segmentation (legacy contour-quad detection)")
    ap.add_argument("--no-dewarp", action="store_true",
                    help="skip warped-page grid dewarp (perspective rectify only)")
    ap.add_argument("--figure-backend", choices=["diffusion", "procedural", "folder"],
                    default="diffusion", help="figure replacement engine")
    ap.add_argument("--figure-folder", default="",
                    metavar="DIR",
                    help="folder of replacement images (required when --figure-backend=folder)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    image = args.image or input("Path to document image: ").strip().strip('"')
    if not image or not os.path.isfile(image):
        print(f"error: input image not found: {image!r}")
        return 2

    cfg = Config(
        tables=not args.no_tables,
        figures=not args.no_figures,
        logos=not args.no_figures,
        degrade=not args.no_degrade,
        verify=not args.no_verify,
        write_scene_output=not args.no_scene,
        segment_document=not args.no_segment,
        dewarp_warped=not args.no_dewarp,
        figure_backend=args.figure_backend,
        figure_folder=args.figure_folder,
        device=args.device,
    )
    os.makedirs(args.out, exist_ok=True)
    res = Pipeline(config=cfg).run(image, args.out)

    if res.verify_report:
        print(res.verify_report.summary())
        if res.verify_report.leaked_tokens:
            print("  LEAKED:", res.verify_report.leaked_tokens[:20])
        if res.verify_report.too_similar:
            print("  TOO SIMILAR (figures/logos):", res.verify_report.too_similar)
    if res.dropped:
        print("DROPPED: failed the privacy/trademark gate after all retries.")
    print("outputs in:", args.out, "->", sorted(os.listdir(args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
