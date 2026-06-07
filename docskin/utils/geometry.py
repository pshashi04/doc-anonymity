"""Geometry + imaging helpers (classical CV only, no model weights)."""
from __future__ import annotations

from typing import List, Tuple
import numpy as np
import cv2


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    return np.array([
        pts[np.argmin(s)],   # tl  (smallest x+y)
        pts[np.argmin(d)],   # tr  (smallest y-x)
        pts[np.argmax(s)],   # br  (largest x+y)
        pts[np.argmax(d)],   # bl  (largest y-x)
    ], dtype="float32")


def quad_target_size(quad: np.ndarray) -> Tuple[int, int]:
    """Output (w, h) for a rectified page derived from quad side lengths."""
    (tl, tr, br, bl) = quad
    w = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    h = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    return int(round(w)), int(round(h))


def warp_to_page(image: np.ndarray, quad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Perspective-rectify the document region. Returns (page_img, H scene->page)."""
    quad = order_quad(quad)
    w, h = quad_target_size(quad)
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    H = cv2.getPerspectiveTransform(quad, dst)
    page = cv2.warpPerspective(image, H, (w, h))
    return page, H


def warp_page_into_scene(page: np.ndarray, scene: np.ndarray,
                         H_scene_to_page: np.ndarray) -> np.ndarray:
    """Paste a (re-skinned) rectified page back into the original scene."""
    H_inv = np.linalg.inv(H_scene_to_page)
    sh, sw = scene.shape[:2]
    warped = cv2.warpPerspective(page, H_inv, (sw, sh))
    mask = np.zeros((sh, sw), dtype="uint8")
    ph, pw = page.shape[:2]
    corners = np.array([[[0, 0], [pw, 0], [pw, ph], [0, ph]]], dtype="float32")
    scene_corners = cv2.perspectiveTransform(corners, H_inv).astype("int32")
    cv2.fillConvexPoly(mask, scene_corners[0], 255)
    out = scene.copy()
    out[mask == 255] = warped[mask == 255]
    return out
