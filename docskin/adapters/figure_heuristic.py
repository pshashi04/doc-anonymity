"""Conservative classical figure/logo detector.

Two signals, then merge + de-duplicate:
  1. Bordered boxes  — large 4-corner rectangle contours (logo frames, image
     frames) that are not tables.
  2. Non-text blobs  — dense ink left after erasing OCR text + table rules.

Classification: small region in the top band -> 'logo'; high colour variance ->
'photo'; otherwise 'figure'. Tuned for precision (don't clobber text); a learned
layout model replaces it behind the same FigureAdapter interface later.
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np
import cv2

from .figure_base import FigureAdapter, FigureRegion

BBox = Tuple[float, float, float, float]


def _iou_contained(a: BBox, b: BBox) -> float:
    """Fraction of box a's area covered by its intersection with b."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    area_a = aw * ah
    return inter / area_a if area_a > 0 else 0.0


class HeuristicFigureDetector(FigureAdapter):
    name = "heuristic"

    def __init__(self, min_area_frac: float = 0.003, max_area_frac: float = 0.45,
                 logo_area_frac: float = 0.06, logo_top_frac: float = 0.32):
        self.min_area_frac = min_area_frac
        self.max_area_frac = max_area_frac
        self.logo_area_frac = logo_area_frac
        self.logo_top_frac = logo_top_frac

    def detect(self, page_bgr: np.ndarray, text_boxes: List[BBox],
               table_boxes: List[BBox]) -> List[FigureRegion]:
        H, W = page_bgr.shape[:2]
        area_page = H * W
        gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, ink = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Drop any page-edge frame (dewarp/scan artifact) so inner boxes (logo /
        # figure frames) surface as top-level contours instead of being children.
        mb = max(2, int(0.02 * min(H, W)))
        ink[:mb] = 0; ink[-mb:] = 0; ink[:, :mb] = 0; ink[:, -mb:] = 0

        # --- signal 1: bordered rectangles (logo frames / image frames) ---
        # Use the raw mask (no dilation) so interior text doesn't bridge the
        # border, and accept by rectangularity rather than exact corner count.
        cnts, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rect_boxes: List[BBox] = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.min_area_frac * area_page or area > self.max_area_frac * area_page:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if not (0.18 < w / max(1, h) < 6.0):
                continue
            # rectangularity: how well the contour fills its rotated min-area box
            (_, (rw, rh), _) = cv2.minAreaRect(c)
            rect_area = rw * rh
            hull_area = cv2.contourArea(cv2.convexHull(c))
            rectangular = rect_area > 0 and hull_area / rect_area > 0.85
            approx = cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True)
            if rectangular or len(approx) == 4:
                rect_boxes.append((float(x), float(y), float(w), float(h)))

        # --- signal 2: dense non-text blobs (erase text + table rules first) ---
        clean = ink.copy()
        for (bx, by, bw, bh) in text_boxes:
            pad = int(0.25 * bh) + 2
            cv2.rectangle(clean, (int(bx) - pad, int(by) - pad),
                          (int(bx + bw) + pad, int(by + bh) + pad), 0, -1)
        for (tx, ty, tw, th) in table_boxes:
            cv2.rectangle(clean, (int(tx), int(ty)), (int(tx + tw), int(ty + th)), 0, -1)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
        cnts2, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blob_boxes: List[BBox] = []
        for c in cnts2:
            area = cv2.contourArea(c)
            if area < self.min_area_frac * area_page:
                continue
            x, y, w, h = cv2.boundingRect(c)
            fill = area / max(1.0, w * h)
            if fill > 0.35 and 0.15 < w / max(1, h) < 8.0:
                blob_boxes.append((float(x), float(y), float(w), float(h)))

        candidates = rect_boxes + blob_boxes

        # drop anything mostly inside a table
        candidates = [b for b in candidates
                      if all(_iou_contained(b, t) < 0.6 for t in table_boxes)]
        # size filter
        candidates = [b for b in candidates
                      if self.min_area_frac * area_page <= b[2] * b[3] <= self.max_area_frac * area_page]

        # de-duplicate: drop boxes >70% contained in a larger candidate
        candidates.sort(key=lambda b: b[2] * b[3], reverse=True)
        kept: List[BBox] = []
        for b in candidates:
            if any(_iou_contained(b, k) > 0.7 for k in kept):
                continue
            kept.append(b)

        regions: List[FigureRegion] = []
        for (x, y, w, h) in kept:
            cx_c, cy_c = x + w / 2, y + h / 2
            crop = page_bgr[int(y):int(y + h), int(x):int(x + w)]
            colour_std = float(crop.reshape(-1, 3).std(axis=0).mean()) if crop.size else 0.0
            area = w * h
            if area < self.logo_area_frac * area_page and cy_c < self.logo_top_frac * H:
                cat = "logo"
            elif colour_std > 45:
                cat = "photo"
            else:
                cat = "figure"
            regions.append(FigureRegion(bbox=(x, y, w, h), category=cat))

        # --- signal 3: large pictorial regions (illustrations / cover art) ---
        # Saturation + edge density per grid cell; big connected blobs that are
        # not already covered become background figures (text renders on top).
        for (px, py, pw, ph) in self._pictorial_regions(page_bgr):
            pbox = (px, py, pw, ph)
            if all(_iou_contained(pbox, k) < 0.5 and _iou_contained(k, pbox) < 0.5
                   for k in kept) and all(_iou_contained(pbox, t) < 0.6 for t in table_boxes):
                regions.append(FigureRegion(bbox=pbox, category="illustration",
                                            is_background=True))
        return regions

    def _pictorial_regions(self, page_bgr: np.ndarray) -> List[BBox]:
        H, W = page_bgr.shape[:2]
        area_page = H * W
        hsv = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2HSV)
        # Gate: a real illustration spans multiple hues; a uniform colour cast
        # (e.g. a bluish photo of a receipt) is a single hue -> not pictorial.
        hue = hsv[:, :, 0].astype(np.int32)
        satmask = hsv[:, :, 1] > 50
        if satmask.sum() > 0:
            hist, _ = np.histogram(hue[satmask], bins=18, range=(0, 180))
            frac = hist / max(1, hist.sum())
            significant_hues = int((frac > 0.05).sum())
            if significant_hues < 2:
                return []
        sat = hsv[:, :, 1].astype(np.float32) / 255.0
        edges = cv2.Canny(cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY), 50, 150)
        gs = max(8, min(H, W) // 16)
        gh, gw = H // gs, W // gs
        if gh < 2 or gw < 2:
            return []
        score = np.zeros((gh, gw), np.float32)
        for i in range(gh):
            for j in range(gw):
                sb = sat[i * gs:(i + 1) * gs, j * gs:(j + 1) * gs]
                eb = edges[i * gs:(i + 1) * gs, j * gs:(j + 1) * gs]
                score[i, j] = 0.6 * float(sb.mean()) + 0.4 * float((eb > 0).mean())
        mask = (score > 0.18).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        out: List[BBox] = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a >= 0.08 * area_page:      # only sizeable pictorial regions
                out.append((float(x), float(y), float(w), float(h)))
        return out
