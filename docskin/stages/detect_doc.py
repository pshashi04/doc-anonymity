"""Stage 2 — Document detection, segmentation & dewarp.

Finds the document in a scene and rectifies it to a flat page, choosing the
right tool for the page's geometry:

  * **tight crop** (page already fills the frame) -> identity, whole image is
    the page;
  * **planar page in a scene** -> segment it from the background and rectify
    with a 4-point homography;
  * **warped page** (curl / fold) -> segment it, fit the four boundary curves
    and rectify with a Coons-patch grid remap.

In every scene case we keep the document **mask** so the re-skinned page is
pasted back into the *exact* region it occupied (see ``stages/composite.py``).

Classical CV only by default; a learned page-segmentation / dewarp model plugs
in behind ``adapters/dewarp_base.DewarpAdapter``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
import cv2

from .. import dewarp as dw


@dataclass
class DetectionResult:
    page_bgr: np.ndarray
    transform: dw.PageTransform
    is_scene: bool
    is_warped: bool = False
    quad: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None


def detect_and_rectify(image: np.ndarray, *, segment: bool = True,
                       allow_warp: bool = True, curvature_thresh: float = 0.012,
                       dewarp_adapter=None) -> DetectionResult:
    """Segment + rectify a document image.

    Args:
        segment: run document segmentation (set False to force the legacy
            contour-quad behaviour / pure tight-crop handling).
        allow_warp: allow the Coons grid dewarp for warped pages.
        curvature_thresh: boundary-curve deviation (fraction of the page
            diagonal) above which the page is treated as warped.
        dewarp_adapter: optional learned ``DewarpAdapter``; overrides the
            classical path entirely.
    """
    h, w = image.shape[:2]

    if dewarp_adapter is not None:
        res = dewarp_adapter.segment_and_rectify(image)
        return DetectionResult(page_bgr=res.page_bgr, transform=res.transform,
                               is_scene=res.is_scene, is_warped=res.is_warped,
                               quad=res.transform.quad, mask=res.mask)

    identity = DetectionResult(
        page_bgr=image.copy(),
        transform=dw.PageTransform(kind="identity", scene_size=(h, w),
                                   page_size=(h, w)),
        is_scene=False)

    if not segment:
        # Legacy behaviour: only rectify when a clean sub-frame quad is found.
        quad_hint = dw._edge_quad(image)
        if quad_hint is None:
            return identity
        page, transform = dw.rectify_perspective(image, quad_hint)
        return DetectionResult(page_bgr=page, transform=transform, is_scene=True,
                               quad=transform.quad, mask=transform.mask)

    # Segment the page from its background (bright-page prior + GrabCut). We do
    # NOT seed with the edge quad: in a tight crop that contour latches onto ink.
    mask = dw.segment_document(image)

    # No real background around the page (it fills the frame) -> tight crop.
    if not dw.looks_like_scene(image, mask):
        return identity

    corners = dw.mask_to_corners(mask)
    if corners is None:
        quad_hint = dw._edge_quad(image)
        if quad_hint is None:
            return identity
        page, transform = dw.rectify_perspective(image, quad_hint, mask=mask)
        return DetectionResult(page_bgr=page, transform=transform, is_scene=True,
                               quad=transform.quad, mask=mask)

    curves = dw.boundary_curves(mask, corners) if allow_warp else None
    diag = float(np.hypot(w, h))
    curl = dw.warpedness(curves, diag) if curves else 0.0

    if curves is not None and curl > curvature_thresh:
        page, transform = dw.rectify_grid(image, mask, curves, corners)
        return DetectionResult(page_bgr=page, transform=transform, is_scene=True,
                               is_warped=True, quad=corners, mask=mask)

    page, transform = dw.rectify_perspective(image, corners, mask=mask)
    return DetectionResult(page_bgr=page, transform=transform, is_scene=True,
                           quad=corners, mask=mask)
