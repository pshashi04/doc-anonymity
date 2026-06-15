"""Stage 6 — Composite. Place the re-skinned page back into the scene.

If the input was a scene (planar or warped), warp the rectified + re-skinned
page back into the original photo using the `PageTransform` produced at
detection — an inverse homography for a planar page, or the inverse grid remap
for a warped one — and blend it inside the document mask so it fills the *exact*
region the original document occupied. For a tight crop the rectified page IS
the output.
"""
from __future__ import annotations

from typing import Optional
import numpy as np

from ..dewarp import PageTransform


def composite(reskinned_page: np.ndarray, scene: Optional[np.ndarray],
              transform: Optional[PageTransform], feather_px: int = 3) -> np.ndarray:
    if scene is None or transform is None or transform.kind == "identity":
        return reskinned_page
    return transform.into_scene(reskinned_page, scene, feather_px=feather_px)
