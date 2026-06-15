"""Document segmentation + dewarping adapter contract.

The default geometry path is classical (``docskin/dewarp.py``) and needs no
weights. A learned page-segmentation / dewarping model — DocTr++ / GeoTr
(backward-mapping flow), DewarpNet, or a U-Net page segmenter — implements this
interface to replace it, and is passed to ``Pipeline(dewarp_adapter=...)``
without any other change.

A backend returns a `DewarpResult` carrying the flat page plus a
``PageTransform`` (from ``docskin.dewarp``) that knows how to paste the
re-skinned page back into the original scene region.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..dewarp import PageTransform


@dataclass
class DewarpResult:
    page_bgr: np.ndarray              # flat, rectified page
    transform: PageTransform         # rectified-page -> scene mapping
    is_scene: bool                   # True if the page sat inside a larger scene
    is_warped: bool = False          # True if a non-planar dewarp was applied
    mask: Optional[np.ndarray] = None  # document mask in scene space (uint8)


class DewarpAdapter:
    name = "base"

    def segment_and_rectify(self, image: np.ndarray) -> DewarpResult:
        raise NotImplementedError
