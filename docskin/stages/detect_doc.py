"""Stage 2 — Document detection & dewarp.

Finds the document quadrilateral in a scene and perspective-rectifies it to a
flat page. For a tight crop (no clear quad / quad ~ full frame) it degrades
gracefully to the identity (whole image is the page).

Classical CV only — a learned document-segmentation model is a Phase 2 swap.
"""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import cv2

from ..utils.geometry import order_quad, warp_to_page


def _largest_quad(image: np.ndarray) -> Optional[np.ndarray]:
    h, w = image.shape[:2]
    area_img = h * w
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        # A document in a scene fills most of the photo. Requiring >50% avoids
        # mistaking an inner rectangle (a table/logo box) for the page edge.
        if area < 0.50 * area_img:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and area > best_area:
            best, best_area = approx, area
    # Reject if the detected quad is essentially the whole frame -> treat as crop.
    if best is not None and best_area < 0.985 * area_img:
        return best.reshape(4, 2).astype("float32")
    return None


def _is_paper_like(image: np.ndarray, quad: np.ndarray) -> bool:
    """Interior of a real document is bright and low-saturation (paper).
    A coloured magazine/poster panel is not, so we shouldn't crop to it."""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2][mask == 255]
    s = hsv[:, :, 1][mask == 255]
    if v.size == 0:
        return False
    return float(v.mean()) > 150.0 and float(s.mean()) < 60.0


def detect_and_rectify(image: np.ndarray
                       ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], bool]:
    """Returns (page_bgr, H_scene_to_page, scene_quad, is_scene)."""
    quad = _largest_quad(image)
    if quad is None:
        return image.copy(), None, None, False
    quad = order_quad(quad)
    if not _is_paper_like(image, quad):
        # graphic/photo page — don't crop to a coloured inner panel
        return image.copy(), None, None, False
    page, H = warp_to_page(image, quad)
    return page, H, quad, True
