"""Deterministic, model-free end-to-end check.

Builds an IDR by hand (a 3x4 table with cells, one logo, one figure), then runs
plan -> synthesize (procedural figure backend) -> annotate, and asserts the
structural + privacy behaviour. Runs with just opencv/pillow/numpy/scipy — no
torch/transformers/diffusers/tesseract — so it works on the local Python too.

    python tests/test_offline.py
"""
from __future__ import annotations

import os
import sys
import json
import random
import tempfile

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docskin.idr import (Document, Page, Element, Style, OriginalContent,
                         Background, new_id)
from docskin.stages import plan as plan_stage
from docskin.stages import synthesize as synth_stage
from docskin.stages import annotate as annotate_stage
from docskin.generators.figure_gen import ProceduralFigureSynth
from docskin.fonts import resolve_font_path
from docskin.utils.phash import distance as phash_distance

W, H = 800, 1000
LOGO_BOX = (50, 50, 220, 110)
FIG_BOX = (300, 600, 320, 260)
TABLE_BOX = (50, 380, 700, 180)


def _make_page() -> np.ndarray:
    """A page with a distinctly-coloured logo block and a noisy figure block."""
    page = np.full((H, W, 3), 250, np.uint8)
    lx, ly, lw, lh = LOGO_BOX
    cv2.rectangle(page, (lx, ly), (lx + lw, ly + lh), (120, 60, 40), -1)  # BGR
    cv2.putText(page, "REALCO", (lx + 10, ly + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    fx, fy, fw, fh = FIG_BOX
    rng = np.random.default_rng(1)
    page[fy:fy + fh, fx:fx + fw] = rng.integers(0, 255, (fh, fw, 3), dtype=np.uint8)
    return page


def _word(wid, text, box, font_path, color=(20, 20, 20)):
    return Element(id=new_id("word", wid), type="word", bbox_aabb=box,
                   style=Style(font_path=font_path, font_size_px=box[3], color_rgb=color),
                   original=OriginalContent(text=text))


def _build_doc() -> Document:
    font = resolve_font_path(serif=False, bold=False)
    font_b = resolve_font_path(serif=False, bold=True)
    grid = [
        ["Description", "Qty", "Unit", "Amount"],
        ["Hydraulic pump", "2", "340.00", "680.00"],
        ["Coupling kit", "5", "29.50", "147.50"],
    ]
    tx, ty, tw, th = TABLE_BOX
    rows_n, cols_n = len(grid), len(grid[0])
    rh = th // rows_n
    col_w = [200, 120, 180, 200]
    col_x = [tx]
    for w in col_w:
        col_x.append(col_x[-1] + w)

    table = Element(id=new_id("table", 0), type="table", bbox_aabb=TABLE_BOX)
    wid = 0
    for ri, row in enumerate(grid):
        ry = ty + ri * rh
        row_el = Element(id=new_id("row", ri), type="row",
                         bbox_aabb=(tx, ry, tw, rh), row_index=ri)
        for ci, cell_text in enumerate(row):
            cx, cw = col_x[ci], col_w[ci]
            is_hdr = (ri == 0)
            fp = font_b if is_hdr else font
            cell = Element(
                id=new_id("cell", ri * cols_n + ci), type="cell",
                bbox_aabb=(cx, ry, cw, rh), row_index=ri, col_index=ci,
                is_header=is_hdr,
                style=Style(font_path=fp, font_size_px=rh * 0.5, color_rgb=(20, 20, 20),
                            weight="bold" if is_hdr else "normal"),
                original=OriginalContent(text=cell_text),
            )
            cell.children.append(_word(wid, cell_text, (cx + 6, ry + 6, cw - 12, rh - 12), fp))
            wid += 1
            row_el.children.append(cell)
        table.children.append(row_el)

    logo = Element(id=new_id("logo", 0), type="logo", bbox_aabb=LOGO_BOX,
                   style=Style(category="logo", dominant_colors=[(40, 60, 120), (240, 240, 240)]))
    figure = Element(id=new_id("figure", 0), type="figure", bbox_aabb=FIG_BOX,
                     style=Style(category="figure",
                                 dominant_colors=[(180, 120, 90), (90, 120, 180), (200, 200, 120)]))

    page = Page(page_id=0, width_px=W, height_px=H,
                background=Background(color_rgb=(255, 255, 255)),
                elements=[logo, table, figure])
    return Document(doc_id="offline", source_type="image", pages=[page])


def main():
    random.seed(0)
    page_bgr = _make_page()
    doc = _build_doc()

    plan_stage.plan(doc)
    out = synth_stage.synthesize(page_bgr, doc, figure_synth=ProceduralFigureSynth(), seed=0)

    assert out.shape == page_bgr.shape, "synth output must match page size"

    # --- table cells re-rendered & content replaced ---
    cells = [e for e in doc.pages[0].all_elements() if e.type == "cell"]
    assert len(cells) == 12, "expected 12 cells (3x4)"
    orig_join = " ".join(c.original.text for c in cells)
    syn_join = " ".join(c.synthetic.text or "" for c in cells)
    assert syn_join.strip(), "cells must have synthetic text"
    assert syn_join != orig_join, "cell content must be replaced"
    assert any(c.is_header for c in cells), "header cells must be flagged"

    # --- logo got a fake company wordmark ---
    logo = next(e for e in doc.pages[0].all_elements() if e.type == "logo")
    assert logo.synthetic.text, "logo must get a fake company name"

    # --- COCO labels include the new structure ---
    coco = annotate_stage.to_coco(doc, "offline_synthetic.png")
    cats = {c["name"]: c["id"] for c in coco["categories"]}
    by_cat = {}
    for a in coco["annotations"]:
        name = next(n for n, i in cats.items() if i == a["category_id"])
        by_cat.setdefault(name, []).append(a)
    assert len(by_cat.get("table", [])) == 1, "one table annotation"
    assert len(by_cat.get("cell", [])) == 12, "twelve cell annotations"
    assert len(by_cat.get("figure", [])) == 1, "one figure annotation"
    assert len(by_cat.get("logo", [])) == 1, "one logo annotation"
    sample_cell = by_cat["cell"][0]
    assert "row_index" in sample_cell and "col_index" in sample_cell, "cells carry grid idx"

    # --- trademark gate: replacement must differ from the original ---
    def crop(img, box):
        x, y, w, h = [int(v) for v in box]
        return img[y:y + h, x:x + w]
    logo_d = phash_distance(crop(page_bgr, LOGO_BOX), crop(out, LOGO_BOX))
    fig_d = phash_distance(crop(page_bgr, FIG_BOX), crop(out, FIG_BOX))
    assert logo_d >= 10, "replaced logo too similar to original (pHash %d)" % logo_d
    assert fig_d >= 10, "replaced figure too similar to original (pHash %d)" % fig_d

    # --- scrubbed IDR carries no original content ---
    with tempfile.TemporaryDirectory() as d:
        idr_path = os.path.join(d, "idr.json")
        png_path = os.path.join(d, "offline_synthetic.png")
        cv2.imwrite(png_path, out)
        doc.scrub()
        doc.save_json(idr_path, include_original=False)
        blob = json.load(open(idr_path))
        assert "REALCO" not in json.dumps(blob), "scrubbed IDR must not leak originals"
        assert os.path.getsize(png_path) > 0

    print("OK  cells=%d  logo_phash=%d  figure_phash=%d  company=%r"
          % (len(cells), logo_d, fig_d, logo.synthetic.text))
    print("PASS tests/test_offline.py")


if __name__ == "__main__":
    main()
