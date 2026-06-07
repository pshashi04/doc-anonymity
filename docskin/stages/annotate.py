"""Stage 8 — Annotate. Export ground truth from the IDR (labels are exact
because the system placed every element). Coordinates are in rectified-page
space, which is the clean training image written by the pipeline.
"""
from __future__ import annotations

import json
from typing import Dict, Any
from ..idr import Document

_CATS = ["text_line", "word", "table", "cell", "figure", "logo", "chart",
         "barcode", "signature", "stamp", "rule", "form_field"]


def to_coco(doc: Document, image_filename: str) -> Dict[str, Any]:
    cat_id = {c: i + 1 for i, c in enumerate(_CATS)}
    page = doc.pages[0]
    images = [{
        "id": 1, "file_name": image_filename,
        "width": page.width_px, "height": page.height_px,
    }]
    annotations = []
    ann_id = 1
    for el in page.all_elements():
        if el.type not in cat_id:
            continue
        x, y, w, h = el.bbox_aabb
        ann = {
            "id": ann_id,
            "image_id": 1,
            "category_id": cat_id[el.type],
            "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
            "area": round(w * h, 2),
            "iscrowd": 0,
            # synthetic text is safe to ship; it is NOT real content
            "text": el.synthetic.text,
            "reading_order": el.reading_order_idx,
        }
        # table grid info (present on cells / spanning cells)
        if el.row_index is not None:
            ann["row_index"] = el.row_index
        if el.col_index is not None:
            ann["col_index"] = el.col_index
        if el.row_span != 1:
            ann["row_span"] = el.row_span
        if el.col_span != 1:
            ann["col_span"] = el.col_span
        if el.is_header:
            ann["is_header"] = True
        annotations.append(ann)
        ann_id += 1
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": c} for c, i in cat_id.items()],
    }


def save_labels(doc: Document, coco_path: str, idr_path: str, image_filename: str) -> None:
    coco = to_coco(doc, image_filename)
    with open(coco_path, "w") as f:
        json.dump(coco, f, indent=2)
    # IDR is saved scrubbed (no original content).
    doc.save_json(idr_path, include_original=False)
