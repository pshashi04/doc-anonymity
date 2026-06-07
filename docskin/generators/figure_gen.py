"""Figure replacement synthesizers.

Three backends behind one tiny interface (`FigureSynth.generate`), selected by
`Config.figure_backend`:

  - `DiffusionFigureSynth` — model-first. Stable Diffusion 2 inpainting via
    `diffusers.AutoPipelineForInpainting`; regenerates the whole figure region
    from a neutral prompt so it never reproduces the original. Lazy-imports torch
    and diffusers, with an actionable error if they are missing.
  - `ProceduralFigureSynth` — always-runnable fallback. A palette-preserving
    abstract placeholder (gradient + soft shapes) sized to the figure box.
  - `FolderFigureSynth` — picks a random image from a user-supplied folder,
    resizes it to fit the figure region, and pastes it in. No model required;
    the pHash gate in verify.py still confirms dissimilarity from the original.

Both return a BGR ndarray the same height/width as the requested region; the
caller composites it over the inpainted paper. A pHash gate in verify.py confirms
the result is visually dissimilar from the original.
"""
from __future__ import annotations

import glob
import os
from typing import List, Optional, Tuple
import numpy as np
import cv2

_NEUTRAL_PROMPT = ("a plain abstract placeholder illustration, neutral colors, "
                   "generic, non-branded, soft geometric shapes")


class FigureSynth:
    name = "base"

    def generate(self, region_bgr: np.ndarray,
                 colors: Optional[List[Tuple[int, int, int]]] = None,
                 prompt: Optional[str] = None, seed: int = 0) -> np.ndarray:
        raise NotImplementedError


class ProceduralFigureSynth(FigureSynth):
    """Deterministic, dependency-free palette-preserving placeholder."""
    name = "procedural"

    def generate(self, region_bgr: np.ndarray,
                 colors: Optional[List[Tuple[int, int, int]]] = None,
                 prompt: Optional[str] = None, seed: int = 0) -> np.ndarray:
        h, w = region_bgr.shape[:2]
        h, w = max(2, h), max(2, w)
        rng = np.random.default_rng(seed)
        pal = [tuple(int(c) for c in rgb)[:3] for rgb in (colors or [])] or \
              [(180, 190, 205), (120, 140, 170)]
        # Vertical gradient between the two most dominant colours (RGB -> BGR).
        c0 = np.array(pal[0][::-1], dtype=np.float32)
        c1 = np.array(pal[min(1, len(pal) - 1)][::-1], dtype=np.float32)
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        grad = c0[None, None, :] * (1 - t) + c1[None, None, :] * t
        canvas = np.clip(np.repeat(grad, w, axis=1), 0, 255).astype(np.uint8)
        # A few soft shapes from the remaining palette (draw on uint8 for OpenCV).
        for i in range(3):
            col = tuple(int(v) for v in pal[i % len(pal)][::-1])
            cx, cy = int(rng.uniform(0, w)), int(rng.uniform(0, h))
            rad = int(rng.uniform(0.12, 0.32) * max(h, w))
            shape = canvas.copy()
            cv2.circle(shape, (cx, cy), max(2, rad), col, -1)
            canvas = cv2.addWeighted(canvas, 0.7, shape, 0.3, 0)
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (90, 90, 90), max(1, h // 100))
        return canvas


class DiffusionFigureSynth(FigureSynth):
    """Stable-Diffusion-2 inpainting backend (model-first)."""
    name = "diffusion"

    def __init__(self, model_id: str = "stabilityai/stable-diffusion-2-inpainting",
                 device: str = "auto", steps: int = 30, guidance: float = 7.5):
        self.model_id = model_id
        self.device = device
        self.steps = steps
        self.guidance = guidance
        self._pipe = None

    def _ensure(self):
        if self._pipe is not None:
            return
        try:
            import torch
            from diffusers import AutoPipelineForInpainting
        except Exception as e:  # pragma: no cover - exercised only on model env
            raise RuntimeError(
                "DiffusionFigureSynth needs torch + diffusers. Install with:\n"
                "  pip install torch diffusers accelerate transformers\n"
                f"(import failed: {e})"
            )
        dev = self.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if dev == "cuda" else torch.float32
        pipe = AutoPipelineForInpainting.from_pretrained(self.model_id, torch_dtype=dtype)
        pipe = pipe.to(dev)
        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass
        self._pipe = pipe
        self._torch = torch
        self._dev = dev

    def generate(self, region_bgr: np.ndarray,
                 colors: Optional[List[Tuple[int, int, int]]] = None,
                 prompt: Optional[str] = None, seed: int = 0) -> np.ndarray:
        self._ensure()
        from PIL import Image
        h, w = region_bgr.shape[:2]
        size = 512
        rgb = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((size, size))
        mask = Image.new("L", (size, size), 255)  # regenerate the whole region
        gen = self._torch.Generator(device=self._dev).manual_seed(int(seed))
        result = self._pipe(
            prompt=prompt or _NEUTRAL_PROMPT,
            image=pil, mask_image=mask,
            num_inference_steps=self.steps, guidance_scale=self.guidance,
            generator=gen,
        ).images[0]
        result = result.resize((max(1, w), max(1, h)))
        return cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)


class FolderFigureSynth(FigureSynth):
    """Replaces figure regions with a random image picked from a folder.

    Supported formats: jpg, jpeg, png, bmp, tiff, webp. The picked image is
    resized to fit the target region. Sampling is seeded so a full pipeline
    run is reproducible given the same seed.
    """
    name = "folder"
    _EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")

    def __init__(self, folder: str):
        if not folder:
            raise ValueError(
                "FolderFigureSynth: figure_folder must be set when "
                "figure_backend='folder'. Pass a path to a directory of images."
            )
        if not os.path.isdir(folder):
            raise ValueError(
                f"FolderFigureSynth: figure_folder={folder!r} does not exist "
                "or is not a directory."
            )
        paths = []
        for ext in self._EXTS:
            paths.extend(glob.glob(os.path.join(folder, ext)))
            paths.extend(glob.glob(os.path.join(folder, ext.upper())))
        if not paths:
            raise ValueError(
                f"FolderFigureSynth: no jpg/png/bmp/tiff/webp images found in "
                f"{folder!r}. Add replacement images to this folder."
            )
        self._paths = sorted(set(paths))

    def generate(self, region_bgr: np.ndarray,
                 colors: Optional[List[Tuple[int, int, int]]] = None,
                 prompt: Optional[str] = None, seed: int = 0) -> np.ndarray:
        h, w = region_bgr.shape[:2]
        rng = np.random.default_rng(seed)
        path = self._paths[int(rng.integers(0, len(self._paths)))]
        img = cv2.imread(path)
        if img is None:
            # unreadable file — fall back to procedural for this region
            return ProceduralFigureSynth().generate(region_bgr, colors=colors, seed=seed)
        return cv2.resize(img, (max(1, w), max(1, h)), interpolation=cv2.INTER_AREA)


def make_figure_synth(backend: str = "procedural",
                      model_id: str = "stabilityai/stable-diffusion-2-inpainting",
                      device: str = "auto",
                      folder: str = "") -> FigureSynth:
    if backend == "diffusion":
        return DiffusionFigureSynth(model_id=model_id, device=device)
    if backend == "folder":
        return FolderFigureSynth(folder=folder)
    return ProceduralFigureSynth()
