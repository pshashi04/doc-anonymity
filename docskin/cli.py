"""Command-line entrypoint:  python -m docskin.cli INPUT.png -o OUT_DIR"""
from __future__ import annotations

import argparse
from .pipeline import Pipeline
from .config import Config


def main():
    ap = argparse.ArgumentParser(description="Layout-preserving document anonymiser (Phase 1).")
    ap.add_argument("input", help="input jpg/png document image")
    ap.add_argument("-o", "--out", default="out", help="output directory")
    ap.add_argument("--no-degrade", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--no-scene", action="store_true", help="skip scene re-composite")
    ap.add_argument("--no-segment", action="store_true",
                    help="skip document segmentation (legacy contour-quad detection)")
    ap.add_argument("--no-dewarp", action="store_true",
                    help="skip warped-page grid dewarp (perspective rectify only)")
    ap.add_argument("--no-tables", action="store_true", help="skip table structure recognition")
    ap.add_argument("--no-figures", action="store_true", help="skip figure/logo replacement")
    ap.add_argument("--figure-backend", choices=["diffusion", "procedural", "folder"],
                    default="diffusion", help="figure replacement engine")
    ap.add_argument("--figure-folder", default="",
                    metavar="DIR",
                    help="folder of replacement images (required when --figure-backend=folder)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    cfg = Config(degrade=not args.no_degrade, verify=not args.no_verify,
                 write_scene_output=not args.no_scene,
                 segment_document=not args.no_segment,
                 dewarp_warped=not args.no_dewarp,
                 tables=not args.no_tables, figures=not args.no_figures,
                 logos=not args.no_figures, figure_backend=args.figure_backend,
                 figure_folder=args.figure_folder, device=args.device)
    res = Pipeline(config=cfg).run(args.input, args.out)
    if res.verify_report:
        print(res.verify_report.summary())
        if res.verify_report.leaked_tokens:
            print("  leaked:", res.verify_report.leaked_tokens[:20])
    print("wrote outputs to:", res.out_dir)


if __name__ == "__main__":
    main()
