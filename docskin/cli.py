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
    args = ap.parse_args()

    cfg = Config(degrade=not args.no_degrade, verify=not args.no_verify,
                 write_scene_output=not args.no_scene)
    res = Pipeline(config=cfg).run(args.input, args.out)
    if res.verify_report:
        print(res.verify_report.summary())
        if res.verify_report.leaked_tokens:
            print("  leaked:", res.verify_report.leaked_tokens[:20])
    print("wrote outputs to:", res.out_dir)


if __name__ == "__main__":
    main()
