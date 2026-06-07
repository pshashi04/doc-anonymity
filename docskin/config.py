"""Pipeline configuration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    degrade: bool = True
    degrade_seed: int = 0
    verify: bool = True
    leak_threshold: int = 0          # max allowed real-token survivals
    write_scene_output: bool = True  # also paste re-skinned page back into scene
    ocr_min_conf: float = 30.0
    robust_ocr: bool = False         # multi-pass OCR for stylized/low-contrast/sparse text
    max_attempts: int = 5            # reseed + retry synthesis if privacy gate fails
    detect_tables: bool = True
    table_backend: str = "composite"   # composite | lines | whitespace | tatr
    detect_figures: bool = True
    replacement_dir: Optional[str] = None   # folder of images to use for figure/logo replacement
    fig_min_hamming: int = 8         # min perceptual distance original vs synthetic figure
    min_coverage: float = 0.45       # min fraction of content area detected; else REVIEW/drop
