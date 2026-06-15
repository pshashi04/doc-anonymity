"""Pipeline configuration."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    degrade: bool = True
    degrade_seed: int = 0
    verify: bool = True
    leak_threshold: int = 0          # max allowed real-token survivals
    write_scene_output: bool = True  # also paste re-skinned page back into scene
    ocr_min_conf: float = 30.0
    max_attempts: int = 5            # reseed + retry synthesis if a gate fails

    # --- document detection / segmentation / dewarp (see dewarp.py) ---
    segment_document: bool = True    # segment the page off its background (scenes)
    dewarp_warped: bool = True       # rectify curled/folded pages with a grid remap
    dewarp_curvature_thresh: float = 0.012  # boundary curl (frac. of page diagonal)
                                           # above which the grid dewarp kicks in
    composite_feather_px: int = 3    # edge feather when pasting the page back

    # --- structure recognition (model-first; see adapters/*) ---
    tables: bool = True              # detect + re-render table cells (Table Transformer)
    figures: bool = True             # replace figures (DocLayout-YOLO + figure synth)
    logos: bool = True               # replace logos with fake brand marks
    device: str = "auto"             # "auto" | "cpu" | "cuda"

    # model checkpoints
    table_detect_model: str = "microsoft/table-transformer-detection"
    table_struct_model: str = "microsoft/table-transformer-structure-recognition"
    layout_model: str = "juliozhao/DocLayout-YOLO-DocStructBench"
    inpaint_model: str = "stabilityai/stable-diffusion-2-inpainting"

    # detection confidences
    table_detect_conf: float = 0.6
    table_struct_conf: float = 0.5
    layout_conf: float = 0.25

    # figure replacement backend: "diffusion" | "procedural" | "folder"
    # "folder" picks a random image from figure_folder and resizes it to fit.
    figure_backend: str = "diffusion"

    # path to a folder of images used when figure_backend="folder"
    # any jpg/png inside (non-recursive) is eligible; picked randomly per region
    figure_folder: str = ""

    # trademark gate: min pHash Hamming distance original vs replacement
    trademark_phash_min_hamming: int = 10
