"""Document segmentation + dewarping (core, classical-CV only).

Two responsibilities, both needed for documents photographed in a scene:

  1. **Segmentation** — isolate the page from a (possibly cluttered) background
     so we re-skin only the document and paste the result back into the *exact*
     region it occupied. We use GrabCut seeded from a coarse quad/edge estimate,
     with Otsu / border-colour fallbacks so the pipeline always produces a mask.

  2. **Dewarping** — rectify the page to a flat image. For a near-planar page a
     4-point homography is exact and fast. For a *warped* page (curl/fold) a
     single homography cannot remove the bend, so we fit the four page-boundary
     curves and rectify with a **Coons-patch grid remap** (`cv2.remap`), then
     invert that mapping to reinsert the re-skinned page into the warped region.

`PageTransform` is the single object the pipeline carries from detection to
compositing: it knows how to map the rectified page back into scene space for
all three regimes (identity / perspective / grid).

This is deliberately model-free (opencv + numpy + scipy) so the whole geometry
path runs in the offline/core install. A learned page-segmentation / dewarp
model (DocTr++ / GeoTr / DewarpNet) plugs in behind ``adapters/dewarp_base.py``
without touching the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import cv2

from .utils.geometry import order_quad, quad_target_size


# --------------------------------------------------------------------------- #
# segmentation
# --------------------------------------------------------------------------- #
def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the biggest connected blob (drops background speckle)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return mask
    # label 0 is background; pick the largest non-background area.
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Flood-fill from the border and OR the inverse back in to close holes."""
    h, w = mask.shape[:2]
    ff = mask.copy()
    pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 255)
    holes = cv2.bitwise_not(ff)
    return cv2.bitwise_or(mask, holes)


def _edge_quad(image: np.ndarray) -> Optional[np.ndarray]:
    """Coarse page quad from edges (the old contour heuristic, kept as a hint)."""
    h, w = image.shape[:2]
    area_img = float(h * w)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.10 * area_img:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and area > best_area:
            best, best_area = approx, area
    if best is not None:
        return best.reshape(4, 2).astype("float32")
    return None


def _border_color_mask(image: np.ndarray) -> np.ndarray:
    """Fallback: foreground = pixels far from the median border colour."""
    h, w = image.shape[:2]
    b = np.concatenate([
        image[:max(1, h // 20)].reshape(-1, 3), image[-max(1, h // 20):].reshape(-1, 3),
        image[:, :max(1, w // 20)].reshape(-1, 3), image[:, -max(1, w // 20):].reshape(-1, 3),
    ])
    bg = np.median(b, axis=0)
    dist = np.linalg.norm(image.astype(np.float32) - bg[None, None, :], axis=2)
    thr = max(25.0, float(np.percentile(dist, 60)))
    mask = (dist > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return mask


def _border_coverage(mask: np.ndarray) -> float:
    """Fraction of the 1-px frame perimeter that is foreground."""
    h, w = mask.shape[:2]
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return float((edge > 0).mean())


def _page_prior(small: np.ndarray) -> np.ndarray:
    """Coarse page mask: the large *paper-like* (bright) region.

    Documents are light paper; the page is the bright side of an Otsu split,
    morphologically closed so ink merges back into the sheet, then taken as the
    largest filled blob. If the bright side just lines the frame border (i.e.
    the background is the bright one and the page is darker/inset), fall back to
    its complement so the inset page wins.
    """
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sh, sw = gray.shape[:2]
    k = max(3, int(0.02 * min(sh, sw)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def candidate(binary):
        m = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, ker)
        m = _fill_holes(_largest_component(m))
        return m

    bright = candidate(otsu)
    frac = float((bright > 0).mean())
    # If "bright" merely frames the border but is not a coherent inset page,
    # the inset (darker) region is the page.
    if _border_coverage(bright) > 0.9 and frac < 0.97:
        dark = candidate(cv2.bitwise_not(otsu))
        if 0.05 < float((dark > 0).mean()) < frac:
            return dark
    return bright


def segment_document(image: np.ndarray, quad_hint: Optional[np.ndarray] = None,
                     max_dim: int = 1024, iters: int = 5) -> np.ndarray:
    """Return a uint8 {0,255} mask of the document region in scene coordinates.

    A bright-page prior locates the sheet; GrabCut (seeded from that prior, or
    from a quad hint when given) refines the page edges precisely. A page that
    fills the frame is returned whole (the crop signal), and a border-colour
    threshold is the last-resort fallback. The result is one filled blob.
    """
    h, w = image.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
        if scale < 1.0 else image.copy()
    sh, sw = small.shape[:2]

    if quad_hint is not None:
        prior = np.zeros((sh, sw), np.uint8)
        cv2.fillConvexPoly(prior, (order_quad(quad_hint) * scale).astype(np.int32), 255)
    else:
        prior = _page_prior(small)

    # Page fills the frame -> tight crop; return it whole.
    if float((prior > 0).mean()) >= 0.97:
        out = np.full((sh, sw), 255, np.uint8)
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST) if scale < 1.0 else out

    # Seed GrabCut from the prior and refine the page boundary.
    mask = None
    try:
        gc = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
        gc[prior > 0] = cv2.GC_PR_FGD
        core = cv2.erode(prior, np.ones((max(3, sh // 40),) * 2, np.uint8))
        gc[core > 0] = cv2.GC_FGD
        far_bg = cv2.dilate(prior, np.ones((max(3, sh // 25),) * 2, np.uint8))
        gc[far_bg == 0] = cv2.GC_BGD
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(small, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
        fg = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if fg.sum() > 0.02 * 255 * sh * sw:
            mask = fg
    except Exception:
        mask = None

    if mask is None:
        mask = prior if prior.sum() else _border_color_mask(small)

    mask = _fill_holes(_largest_component(mask))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if scale < 1.0:
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


# --------------------------------------------------------------------------- #
# corners + boundary curves
# --------------------------------------------------------------------------- #
def looks_like_scene(image: np.ndarray, mask: np.ndarray,
                     color_thresh: float = 25.0) -> bool:
    """Decide if the page sits on a *background* (scene) vs fills the frame (crop).

    A tight crop has no real surround — the area outside any detected blob is
    just more paper, so it looks like the document. A scene has a margin of
    background (desk/table/etc.) around the page that differs materially in
    colour from the paper. We compare the border-band-outside-the-mask against
    the document interior; a clear difference (and a real margin) means a scene.
    """
    h, w = mask.shape[:2]
    frac = float((mask > 0).sum()) / float(max(1, h * w))
    if frac >= 0.985 or frac < 0.05:
        return False
    band = max(2, int(0.06 * min(h, w)))
    border = np.zeros((h, w), bool)
    border[:band], border[-band:], border[:, :band], border[:, -band:] = True, True, True, True
    bg_sel = border & (mask == 0)
    doc_sel = mask > 0
    if bg_sel.sum() < 0.01 * h * w:        # page reaches the frame border -> crop
        return False
    bg_mean = image[bg_sel].mean(axis=0)
    doc_mean = image[doc_sel].mean(axis=0)
    return float(np.linalg.norm(bg_mean - doc_mean)) > color_thresh


def mask_to_corners(mask: np.ndarray) -> Optional[np.ndarray]:
    """Four page corners (TL, TR, BR, BL) from a document mask.

    Uses the extreme points of the largest contour in the (x+y)/(x-y) bases,
    which is robust even when the page *edges* are curved (corners still sit at
    the extremes of the blob).
    """
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    s = c.sum(axis=1)
    d = (c[:, 0] - c[:, 1])
    tl = c[np.argmin(s)]
    br = c[np.argmax(s)]
    tr = c[np.argmax(d)]
    bl = c[np.argmin(d)]
    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    return quad


def _largest_contour(mask: np.ndarray) -> Optional[np.ndarray]:
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)


def _nearest_index(contour: np.ndarray, pt: np.ndarray) -> int:
    return int(np.argmin(np.sum((contour - pt[None, :]) ** 2, axis=1)))


def _arc(contour: np.ndarray, i0: int, i1: int) -> np.ndarray:
    """Contour points from index i0 to i1 walking forward (cyclic)."""
    n = len(contour)
    if i1 >= i0:
        idx = np.arange(i0, i1 + 1)
    else:
        idx = np.concatenate([np.arange(i0, n), np.arange(0, i1 + 1)])
    return contour[idx % n]


def _as_param_curve(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, xs, ys) with t the normalised cumulative arc-length in [0,1]."""
    if len(pts) == 1:
        pts = np.repeat(pts, 2, axis=0)
    seg = np.sqrt(np.sum(np.diff(pts, axis=0) ** 2, axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1] if cum[-1] > 1e-6 else 1.0
    return cum / total, pts[:, 0], pts[:, 1]


# the side joining each unordered corner pair
_SIDE_OF_PAIR = {
    frozenset(("tl", "tr")): "top",
    frozenset(("tr", "br")): "right",
    frozenset(("br", "bl")): "bottom",
    frozenset(("bl", "tl")): "left",
}
# canonical start corner for each side (so all curves run the same way)
_START_OF_SIDE = {"top": "tl", "bottom": "bl", "left": "tl", "right": "tr"}


def boundary_curves(mask: np.ndarray, corners: np.ndarray
                    ) -> Optional[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Split the page outline into top/bottom/left/right curves.

    The four corners partition the (ordered) contour into four consecutive arcs;
    we sort the corner positions *along the contour* so each adjacent pair always
    bounds one true side, regardless of contour orientation or start point. Each
    curve is parametrised 0->1 and oriented consistently: top/bottom run
    left->right, left/right run top->bottom.
    """
    contour = _largest_contour(mask)
    if contour is None or len(contour) < 4:
        return None
    names = ("tl", "tr", "br", "bl")
    idx = {nm: _nearest_index(contour, corners[i]) for i, nm in enumerate(names)}
    if len(set(idx.values())) < 4:
        return None

    pt = {nm: corners[i] for i, nm in enumerate(names)}
    ordered = sorted(names, key=lambda nm: idx[nm])      # corners along the contour

    curves: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in range(4):
        a, b = ordered[k], ordered[(k + 1) % 4]
        side = _SIDE_OF_PAIR.get(frozenset((a, b)))
        if side is None:            # corners not adjacent -> degenerate split
            return None
        arc = _arc(contour, idx[a], idx[b])
        # orient to the canonical start corner of this side
        start = _START_OF_SIDE[side]
        if np.sum((arc[0] - pt[start]) ** 2) > np.sum((arc[-1] - pt[start]) ** 2):
            arc = arc[::-1]
        if len(arc) < 2:
            return None
        curves[side] = _as_param_curve(arc)

    if len(curves) != 4:
        return None
    return curves


def _eval(curve: Tuple[np.ndarray, np.ndarray, np.ndarray], t: np.ndarray
          ) -> Tuple[np.ndarray, np.ndarray]:
    p, xs, ys = curve
    return np.interp(t, p, xs), np.interp(t, p, ys)


def warpedness(curves: Dict, diag: float) -> float:
    """Max deviation of any boundary curve from its straight chord / diagonal.

    0 == perfectly straight edges (a plane); larger == more curl. Used to choose
    between the cheap perspective rectify and the grid dewarp.
    """
    worst = 0.0
    for key in ("top", "bottom", "left", "right"):
        p, xs, ys = curves[key]
        x0, y0, x1, y1 = xs[0], ys[0], xs[-1], ys[-1]
        # distance of each curve point from the chord (x0,y0)->(x1,y1)
        dx, dy = x1 - x0, y1 - y0
        norm = max(1e-6, np.hypot(dx, dy))
        dist = np.abs(dy * (xs - x0) - dx * (ys - y0)) / norm
        worst = max(worst, float(dist.max()))
    return worst / max(1e-6, diag)


# --------------------------------------------------------------------------- #
# page transform (carried from detection to compositing)
# --------------------------------------------------------------------------- #
@dataclass
class PageTransform:
    """Maps the rectified page back into scene space for compositing."""
    kind: str = "identity"                 # identity | perspective | grid
    scene_size: Optional[Tuple[int, int]] = None   # (h, w) of the scene
    page_size: Optional[Tuple[int, int]] = None     # (h, w) of the rectified page
    H: Optional[np.ndarray] = None          # scene->page homography (perspective)
    mask: Optional[np.ndarray] = None        # doc mask in scene space (uint8)
    ins_map_x: Optional[np.ndarray] = None   # scene-shaped page-x lookup (grid)
    ins_map_y: Optional[np.ndarray] = None   # scene-shaped page-y lookup (grid)
    quad: Optional[np.ndarray] = None        # page corners in scene space

    def into_scene(self, page: np.ndarray, scene: np.ndarray,
                   feather_px: int = 3) -> np.ndarray:
        if self.kind == "identity" or self.scene_size is None:
            return page
        sh, sw = self.scene_size
        if self.kind == "perspective" and self.H is not None:
            warped = cv2.warpPerspective(page, np.linalg.inv(self.H), (sw, sh))
        elif self.kind == "grid" and self.ins_map_x is not None:
            warped = cv2.remap(page, self.ins_map_x, self.ins_map_y,
                               interpolation=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        else:
            return page
        return _blend(scene, warped, self.mask, feather_px)


def _blend(scene: np.ndarray, warped: np.ndarray, mask: Optional[np.ndarray],
           feather_px: int) -> np.ndarray:
    sh, sw = scene.shape[:2]
    if mask is None:
        mask = np.full((sh, sw), 255, np.uint8)
    alpha = mask.astype(np.float32) / 255.0
    if feather_px > 0:
        k = feather_px * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    alpha = alpha[..., None]
    out = warped.astype(np.float32) * alpha + scene.astype(np.float32) * (1.0 - alpha)
    return out.astype(np.uint8)


# --------------------------------------------------------------------------- #
# rectification
# --------------------------------------------------------------------------- #
def _target_size(curves: Dict) -> Tuple[int, int]:
    def length(curve):
        _, xs, ys = curve
        return float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
    w = max(length(curves["top"]), length(curves["bottom"]))
    h = max(length(curves["left"]), length(curves["right"]))
    return max(1, int(round(w))), max(1, int(round(h)))


def _coons_maps(curves: Dict, out_w: int, out_h: int
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Dense backward maps (page grid -> scene coords) via a Coons patch."""
    u = np.linspace(0.0, 1.0, out_w)
    v = np.linspace(0.0, 1.0, out_h)
    U, V = np.meshgrid(u, v)                       # (out_h, out_w)

    tx, ty = _eval(curves["top"], u)               # (out_w,)
    bx, by = _eval(curves["bottom"], u)
    lx, ly = _eval(curves["left"], v)              # (out_h,)
    rx, ry = _eval(curves["right"], v)

    # corner points
    p00 = np.array([curves["top"][1][0], curves["top"][2][0]])    # TL
    p10 = np.array([curves["top"][1][-1], curves["top"][2][-1]])  # TR
    p01 = np.array([curves["bottom"][1][0], curves["bottom"][2][0]])   # BL
    p11 = np.array([curves["bottom"][1][-1], curves["bottom"][2][-1]]) # BR

    Tx = tx[None, :] * (1 - V) + bx[None, :] * V
    Ty = ty[None, :] * (1 - V) + by[None, :] * V
    Lx = lx[:, None] * (1 - U) + rx[:, None] * U
    Ly = ly[:, None] * (1 - U) + ry[:, None] * U
    Bx = (p00[0] * (1 - U) * (1 - V) + p10[0] * U * (1 - V)
          + p01[0] * (1 - U) * V + p11[0] * U * V)
    By = (p00[1] * (1 - U) * (1 - V) + p10[1] * U * (1 - V)
          + p01[1] * (1 - U) * V + p11[1] * U * V)

    map_x = (Tx + Lx - Bx).astype(np.float32)
    map_y = (Ty + Ly - By).astype(np.float32)
    return map_x, map_y


def _inverse_maps(map_x: np.ndarray, map_y: np.ndarray, scene_size: Tuple[int, int],
                  coarse: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Invert the page->scene maps into scene->page lookup maps for reinsertion.

    Scatter the (scene -> page) correspondences onto a coarse scene grid with
    scipy's griddata, then upsample to full scene resolution. Coarse keeps the
    Delaunay query cheap while staying smooth.
    """
    from scipy.interpolate import griddata

    sh, sw = scene_size
    out_h, out_w = map_x.shape
    # Subsample the (smooth) correspondence to a coarse page grid so the Delaunay
    # triangulation stays cheap regardless of page resolution.
    src = 96
    ys = np.linspace(0, out_h - 1, min(src, out_h)).astype(int)
    xs = np.linspace(0, out_w - 1, min(src, out_w)).astype(int)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    pts = np.stack([map_x[gy, gx].ravel(), map_y[gy, gx].ravel()], axis=1)
    val = np.stack([gx.ravel().astype(np.float32), gy.ravel().astype(np.float32)], axis=1)

    # query on a coarse scene grid bounded by the sample extent
    x0, x1 = max(0, int(pts[:, 0].min())), min(sw, int(pts[:, 0].max()) + 1)
    y0, y1 = max(0, int(pts[:, 1].min())), min(sh, int(pts[:, 1].max()) + 1)
    gw = min(coarse, max(2, x1 - x0))
    gh = min(coarse, max(2, y1 - y0))
    qx = np.linspace(x0, x1 - 1, gw)
    qy = np.linspace(y0, y1 - 1, gh)
    QX, QY = np.meshgrid(qx, qy)
    grid = griddata(pts, val, (QX, QY), method="linear")
    grid = np.where(np.isfinite(grid), grid, -1.0)

    cmx = cv2.resize(grid[..., 0].astype(np.float32), (x1 - x0, y1 - y0),
                     interpolation=cv2.INTER_LINEAR)
    cmy = cv2.resize(grid[..., 1].astype(np.float32), (x1 - x0, y1 - y0),
                     interpolation=cv2.INTER_LINEAR)
    ins_x = np.full((sh, sw), -1.0, np.float32)
    ins_y = np.full((sh, sw), -1.0, np.float32)
    ins_x[y0:y1, x0:x1] = cmx
    ins_y[y0:y1, x0:x1] = cmy
    return ins_x, ins_y


def rectify_perspective(image: np.ndarray, quad: np.ndarray,
                        mask: Optional[np.ndarray] = None
                        ) -> Tuple[np.ndarray, PageTransform]:
    """4-point homography rectify (+ a perspective reinsertion transform)."""
    quad = order_quad(quad)
    w, h = quad_target_size(quad)
    w, h = max(1, w), max(1, h)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    H = cv2.getPerspectiveTransform(quad, dst)
    page = cv2.warpPerspective(image, H, (w, h))
    sh, sw = image.shape[:2]
    if mask is None:
        mask = np.zeros((sh, sw), np.uint8)
        cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    transform = PageTransform(kind="perspective", scene_size=(sh, sw),
                              page_size=(h, w), H=H, mask=mask, quad=quad)
    return page, transform


def rectify_grid(image: np.ndarray, mask: np.ndarray, curves: Dict,
                 quad: np.ndarray) -> Tuple[np.ndarray, PageTransform]:
    """Coons-patch grid dewarp for a warped page (+ reinsertion maps)."""
    out_w, out_h = _target_size(curves)
    map_x, map_y = _coons_maps(curves, out_w, out_h)
    page = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    sh, sw = image.shape[:2]
    ins_x, ins_y = _inverse_maps(map_x, map_y, (sh, sw))
    # restrict reinsertion strictly to the document mask
    valid = (mask > 0)
    ins_x[~valid] = -1.0
    ins_y[~valid] = -1.0
    transform = PageTransform(kind="grid", scene_size=(sh, sw),
                              page_size=(out_h, out_w), mask=mask,
                              ins_map_x=ins_x, ins_map_y=ins_y, quad=quad)
    return page, transform
