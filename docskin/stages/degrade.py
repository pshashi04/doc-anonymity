"""Stage 7 — Degrade (optional). Domain randomisation toward the real scanned
distribution. Uses Augraphy when installed; otherwise a light OpenCV fallback so
the pipeline always runs.
"""
from __future__ import annotations

import numpy as np
import cv2


def _fallback(img: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = img.astype(np.float32)
    # mild brightness gradient
    h, w = out.shape[:2]
    grad = np.linspace(0.9, 1.08, w, dtype=np.float32)[None, :, None]
    out *= grad
    # gaussian noise
    out += rng.normal(0, rng.uniform(2, 7), out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    # slight blur + jpeg
    if rng.random() < 0.6:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    q = int(rng.integers(60, 92))
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def degrade(img: np.ndarray, enable: bool = True, seed: int = 0) -> np.ndarray:
    if not enable:
        return img
    try:
        from augraphy import default_augraphy_pipeline
        pipeline = default_augraphy_pipeline()
        return pipeline(img)
    except Exception:
        return _fallback(img, seed)
