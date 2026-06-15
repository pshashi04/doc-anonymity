"""Geometry round-trip checks for document segmentation + dewarping.

Synthesises a document placed on a cluttered background — once with a planar
perspective warp and once with an added curl — then verifies the detection
stage:
  * segments the page off the background and rectifies it,
  * flags the warped page as warped (grid dewarp) and the flat one as planar,
  * pastes a re-skinned page back into the *exact* original region (compositing
    is confined to the document mask; the background is left untouched).

Runs with only opencv/numpy/scipy — no models, no OCR.

    python tests/test_dewarp.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docskin.stages import detect_doc, composite


SW, SH = 900, 1200          # scene size
PW, PH = 360, 520           # flat page size


def _make_page() -> np.ndarray:
    """A white page with dark marks (so it stands out from the background)."""
    page = np.full((PH, PW, 3), 245, np.uint8)
    cv2.rectangle(page, (24, 24), (PW - 24, 120), (40, 40, 40), -1)       # header bar
    for i in range(6):
        y = 170 + i * 48
        cv2.rectangle(page, (30, y), (PW - 30, y + 18), (60, 60, 60), -1)  # text lines
    cv2.rectangle(page, (0, 0), (PW - 1, PH - 1), (10, 10, 10), 3)        # border
    return page


def _background() -> np.ndarray:
    rng = np.random.default_rng(7)
    bg = rng.integers(40, 150, (SH, SW, 3), dtype=np.uint8)
    bg = cv2.GaussianBlur(bg, (0, 0), 6)
    cv2.rectangle(bg, (0, 0), (SW, 220), (90, 70, 50), -1)   # a desk-edge band
    return bg


def _place_perspective(page, bg, dst_quad):
    src = np.array([[0, 0], [PW - 1, 0], [PW - 1, PH - 1], [0, PH - 1]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst_quad.astype(np.float32))
    warped = cv2.warpPerspective(page, H, (SW, SH))
    m = np.zeros((SH, SW), np.uint8)
    cv2.fillConvexPoly(m, dst_quad.astype(np.int32), 255)
    scene = bg.copy()
    scene[m > 0] = warped[m > 0]
    return scene, m


def _curl(scene, mask, amp=26.0):
    """Bend straight edges into curves (simulated horizontal curl)."""
    ys, xs = np.indices((SH, SW), dtype=np.float32)
    shift = amp * np.sin(np.pi * xs / SW)
    map_x = xs
    map_y = ys + shift
    s = cv2.remap(scene, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return s, m


def _iou(a, b):
    a, b = a > 0, b > 0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / float(max(1, union))


def _roundtrip_changed_mask(scene, det):
    """Re-skin the page solid magenta, composite back, return the changed mask."""
    skin = np.zeros((det.page_bgr.shape[0], det.page_bgr.shape[1], 3), np.uint8)
    skin[:] = (255, 0, 255)
    out = composite.composite(skin, scene, det.transform, feather_px=2)
    diff = np.abs(out.astype(np.int32) - scene.astype(np.int32)).sum(axis=2)
    return (diff > 60).astype(np.uint8) * 255


def _check(name, scene, gt_mask, expect_warped):
    det = detect_doc.detect_and_rectify(scene)
    assert det.is_scene, f"[{name}] page in a scene must be detected as a scene"
    assert det.transform.kind in ("perspective", "grid"), \
        f"[{name}] unexpected transform {det.transform.kind}"
    if expect_warped:
        assert det.is_warped and det.transform.kind == "grid", \
            f"[{name}] warped page should use the grid dewarp (got {det.transform.kind})"
    else:
        assert not det.is_warped, f"[{name}] planar page should not be flagged warped"

    # segmentation roughly matches the true page region
    seg_iou = _iou(det.mask, gt_mask)
    assert seg_iou > 0.55, f"[{name}] segmentation IoU too low: {seg_iou:.2f}"

    # rectified page is a sensible upright page (taller than wide, like the source)
    ph, pw = det.page_bgr.shape[:2]
    assert ph > pw, f"[{name}] rectified page not upright ({pw}x{ph})"

    # round-trip: the re-skinned page lands inside the original region only
    changed = _roundtrip_changed_mask(scene, det)
    gt_dil = cv2.dilate(gt_mask, np.ones((9, 9), np.uint8))
    inside = np.logical_and(changed > 0, gt_dil > 0).sum()
    total = max(1, (changed > 0).sum())
    precision = inside / float(total)
    rt_iou = _iou(changed, gt_mask)
    assert precision > 0.9, f"[{name}] re-skin bled outside the page (precision {precision:.2f})"
    assert rt_iou > 0.55, f"[{name}] re-skin did not fill the page region (IoU {rt_iou:.2f})"

    print(f"OK  {name:11s} kind={det.transform.kind:11s} warped={det.is_warped} "
          f"seg_iou={seg_iou:.2f} rt_iou={rt_iou:.2f} precision={precision:.2f} "
          f"page={pw}x{ph}")


def main():
    page = _make_page()
    bg = _background()

    # a) planar page, perspective-skewed in the scene
    quad = np.array([[210, 300], [690, 250], [760, 980], [180, 940]], np.float32)
    scene_p, mask_p = _place_perspective(page, bg, quad)
    _check("planar", scene_p, mask_p, expect_warped=False)

    # b) same page, with an added curl that bends its edges
    scene_w, mask_w = _curl(scene_p, mask_p, amp=95.0)
    _check("warped", scene_w, mask_w, expect_warped=True)

    # c) tight crop (page fills the frame): no background -> identity, not a scene
    crop = cv2.resize(page, (SW, SH))
    det = detect_doc.detect_and_rectify(crop)
    assert not det.is_scene and det.transform.kind == "identity", \
        f"tight crop should be identity, got scene={det.is_scene} kind={det.transform.kind}"
    print("OK  tight-crop  kind=identity   (no spurious scene/dewarp)")

    print("PASS tests/test_dewarp.py")


if __name__ == "__main__":
    main()
