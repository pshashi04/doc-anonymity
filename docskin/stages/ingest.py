"""Stage 1 — Ingest. Load a jpg/png into a BGR ndarray."""
from __future__ import annotations

import numpy as np
import cv2


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img
