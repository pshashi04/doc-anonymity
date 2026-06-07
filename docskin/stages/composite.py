"""Stage 6 — Composite. Place the re-skinned page back into the scene.

If the input was a scene crop, warp the rectified+re-skinned page back into the
original photo via the inverse homography. Otherwise the rectified page IS the
output.
"""
from __future__ import annotations

from typing import Optional
import numpy as np

from ..utils.geometry import warp_page_into_scene


def composite(reskinned_page: np.ndarray, scene: Optional[np.ndarray],
              H_scene_to_page: Optional[np.ndarray]) -> np.ndarray:
    if scene is None or H_scene_to_page is None:
        return reskinned_page
    return warp_page_into_scene(reskinned_page, scene, H_scene_to_page)
