"""Intermediate Document Representation (IDR).

The single canonical data structure that flows through every pipeline stage.
Analysis stages WRITE it; synthesis/render stages READ it. Swapping any model
means changing only the stage that produces these objects, never the schema.

Privacy rule: `Element.original` holds real recognised content and exists ONLY
in memory during a job. `Document.scrub()` deletes it before any label/IDR file
is written to disk. Only `Element.synthetic` survives.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Dict, Any


# Element type vocabulary (kept as plain strings for trivial JSON round-trips).
TEXT_TYPES = {"paragraph", "text_line", "word", "form_field", "cell"}
ALL_TYPES = TEXT_TYPES | {
    "figure", "logo", "chart", "table", "row",
    "barcode", "signature", "stamp", "rule", "background",
}

BBox = Tuple[float, float, float, float]  # x, y, w, h  (axis-aligned, page space)
Poly = List[Tuple[float, float]]          # optional polygon for rotated/curved text


@dataclass
class Style:
    # Text styling
    font_family: Optional[str] = None
    font_path: Optional[str] = None          # resolved TTF used for rendering
    font_size_px: Optional[float] = None
    weight: str = "normal"                   # normal | bold
    italic: bool = False
    color_rgb: Optional[Tuple[int, int, int]] = None
    alignment: str = "left"                  # left | center | right
    script: Optional[str] = None
    language: Optional[str] = None
    # Figure / logo styling
    category: Optional[str] = None           # photo | diagram | chart | logo | ...
    dominant_colors: Optional[List[Tuple[int, int, int]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class OriginalContent:
    """TRANSIENT. Never serialised to a shipped artifact."""
    text: Optional[str] = None
    confidence: Optional[float] = None
    content_hash: Optional[str] = None


@dataclass
class SyntheticContent:
    text: Optional[str] = None
    asset_ref: Optional[str] = None          # path/id of a generated figure/logo
    field_type: Optional[str] = None         # name | date | email | currency | ...


@dataclass
class Element:
    id: str
    type: str
    bbox_aabb: BBox
    bbox_poly: Optional[Poly] = None
    rotation_deg: float = 0.0
    z_order: int = 0
    reading_order_idx: Optional[int] = None
    style: Style = field(default_factory=Style)
    original: Optional[OriginalContent] = None
    synthetic: SyntheticContent = field(default_factory=SyntheticContent)
    children: List["Element"] = field(default_factory=list)
    # Table grid coordinates (set only on `cell` elements, by structure.py).
    row_index: Optional[int] = None
    col_index: Optional[int] = None
    row_span: int = 1
    col_span: int = 1
    is_header: bool = False

    def scrub(self) -> None:
        self.original = None
        for c in self.children:
            c.scrub()

    def to_dict(self, include_original: bool = False) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "bbox_aabb": list(self.bbox_aabb),
            "rotation_deg": self.rotation_deg,
            "z_order": self.z_order,
            "reading_order_idx": self.reading_order_idx,
            "style": self.style.to_dict(),
            "synthetic": {k: v for k, v in asdict(self.synthetic).items() if v is not None},
            "children": [c.to_dict(include_original) for c in self.children],
        }
        if self.bbox_poly is not None:
            d["bbox_poly"] = [list(p) for p in self.bbox_poly]
        # Emit grid info only where it is meaningful (cells / spanning cells).
        if self.row_index is not None:
            d["row_index"] = self.row_index
        if self.col_index is not None:
            d["col_index"] = self.col_index
        if self.row_span != 1:
            d["row_span"] = self.row_span
        if self.col_span != 1:
            d["col_span"] = self.col_span
        if self.is_header:
            d["is_header"] = True
        if include_original and self.original is not None:
            d["original"] = {k: v for k, v in asdict(self.original).items() if v is not None}
        return d


@dataclass
class Background:
    color_rgb: Optional[Tuple[int, int, int]] = None
    texture_ref: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class Page:
    page_id: int
    width_px: int
    height_px: int
    dpi: int = 200
    background: Background = field(default_factory=Background)
    elements: List[Element] = field(default_factory=list)

    def all_elements(self) -> List[Element]:
        """Flattened list including table children."""
        out: List[Element] = []

        def walk(e: Element):
            out.append(e)
            for c in e.children:
                walk(c)
        for e in self.elements:
            walk(e)
        return out

    def scrub(self) -> None:
        for e in self.elements:
            e.scrub()

    def to_dict(self, include_original: bool = False) -> Dict[str, Any]:
        return {
            "page_id": self.page_id,
            "width_px": self.width_px,
            "height_px": self.height_px,
            "dpi": self.dpi,
            "background": self.background.to_dict(),
            "elements": [e.to_dict(include_original) for e in self.elements],
        }


@dataclass
class Document:
    doc_id: str
    source_type: str = "image"               # this whole pipeline assumes jpg/png in
    pages: List[Page] = field(default_factory=list)
    # Scene geometry: maps rectified page space <-> original scene image.
    scene_to_page_homography: Optional[List[List[float]]] = None
    scene_quad: Optional[Poly] = None        # the 4 doc corners in the original image
    is_scene: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)

    def scrub(self) -> "Document":
        for p in self.pages:
            p.scrub()
        return self

    def to_dict(self, include_original: bool = False) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source_type": self.source_type,
            "is_scene": self.is_scene,
            "scene_quad": [list(p) for p in self.scene_quad] if self.scene_quad else None,
            "scene_to_page_homography": self.scene_to_page_homography,
            "meta": self.meta,
            "pages": [p.to_dict(include_original) for p in self.pages],
        }

    def save_json(self, path: str, include_original: bool = False) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(include_original), f, indent=2)


def new_id(prefix: str, n: int) -> str:
    return f"{prefix}_{n:05d}"
