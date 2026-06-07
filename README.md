# docskin — layout-preserving document anonymiser

**Input:** a jpg/png of a document (tight crop *or* photographed in a scene).
**Output:** a synthetic look-alike with all real content replaced — text, table
cells, logos and figures — plus exact COCO + IDR labels, behind a privacy gate
that guarantees no real text or imagery survives.

## Pipeline (image in → synthetic doc out)
1. **ingest** — load image
2. **detect_doc** — find the page quad in the scene, perspective-rectify (identity for tight crops)
3. **analyze** — OCR + **table structure recognition (ruled + borderless)** + **figure/logo detection** → IDR

## Table backends
Selectable via `Config(table_backend=...)` or the analyzer's `table_adapter`:
- `composite` (default) — ruled-line detection, then borderless whitespace analysis on uncovered regions. Borderless tables are recovered from the spatial layout of OCR words (column gutters via occupancy profiles) and are re-rendered without inventing grid lines.
- `lines` — ruled tables only. `whitespace` — borderless only.
- `tatr` — Table-Transformer (`microsoft/table-transformer-*`). A real drop-in implementing the same interface; needs `transformers`+`torch` and Hugging Face access for weights, so it runs in an environment with model access rather than the offline default.
4. **plan** — text: typed fake (date/email/currency/id) else gibberish; tables: per-column type inference; figures/logos: tagged
5. **synthesize** — inpaint text, render gibberish (matched font/colour), **redraw table grid + per-cell typed fakes**, **paste procedural synthetic logos/figures**
6. **composite** — warp re-skinned page back into the original scene
7. **degrade** — scan-like domain randomisation (Augraphy if installed, else CV fallback)
8. **annotate** — COCO + scrubbed IDR (labels exact; the system placed every box)
9. **verify** — re-OCR for text leakage **+ perceptual-hash check that every figure/logo changed**; **drop-on-doubt** with reseed-and-retry

Everything flows through the **IDR** (`docskin/idr.py`); `original` content is
transient and scrubbed before any file is written.

## Install
```bash
sudo apt-get install -y tesseract-ocr fonts-dejavu-core
pip install opencv-python-headless pillow numpy pytesseract
# optional, richer degradation:  pip install augraphy
```

## Run (on your own image)
```bash
python run_demo.py path/to/your_document.jpg -o out
python -m docskin.cli path/to/your_document.png -o out
```
Flags: `--no-degrade --no-verify --no-scene --no-tables --no-figures`.
```python
from docskin import Pipeline, Config
res = Pipeline(config=Config()).run("input.png", "out")
print(res.verify_report.summary(), "dropped:", res.dropped)
```

## Outputs
- `<id>_synthetic.png` — clean rectified re-skinned page (training image)
- `<id>_synthetic_scene.png` — re-skinned page composited back into the scene
- `<id>_labels_coco.json` — per-element boxes (text_line/word/table/cell/figure/logo)
- `<id>_idr.json` — full IDR, **scrubbed** of original content
- `assets/` — generated synthetic logo/figure images

## Adapter seams — drop-in upgrades
| Concern | Now (classical, runnable) | Model swap (same interface) |
|---|---|---|
| OCR | Tesseract (`adapters/ocr_tesseract.py`) | Surya / PaddleOCR behind `OCRAdapter` |
| Tables | composite: ruled (`table_lines.py`) + **borderless whitespace** (`table_whitespace.py`) | **Table-Transformer** (`table_tatr.py`) behind `TableAdapter` |
| Figures/logos | heuristic (`adapters/figure_heuristic.py`) | DocLayout-YOLO / DiT behind `FigureAdapter` |
| Doc detection | classical contour quad | learned page segmentation |
| Text synthesis | inpaint + font render | diffusion scene-text-editing |
| Figure synthesis | procedural (`generators/figure_gen.py`) | diffusion inpainting + trademark gate |

## Known limitations (addressed by the swaps above)
- Tables: ruled tables via line morphology; borderless tables via whitespace analysis (needs roughly consistent column alignment). Spanning/nested cells and noisy borderless layouts are where the Table-Transformer backend earns its place.
- Figure category (chart vs photo vs diagram) is approximate without a layout model.
- Classical inpainting can leave faint ghosting on textured ink; the diffusion path removes it.

## Hard real-world cases (and how they're handled)
- **Stylized / low-contrast / sparse text** (magazine covers, faint thermal receipts): enable `robust_ocr=True` (CLI `--robust-ocr`) — multi-pass OCR with upscaling, contrast/inversion/saturation variants and sparse-text PSM modes. Roughly 3x recall on these inputs.
- **Image-dominant pages** (full-bleed cover illustrations, embedded photos): the figure detector finds large pictorial regions (`is_background`) gated on hue diversity so uniform colour casts (e.g. a bluish receipt photo) are NOT mistaken for illustrations. Background figures are painted first and replaced text is rendered on top.
- **Dewarp false-crop**: document rectification now only crops to a quad whose interior is paper-like (bright, low-saturation), so coloured magazine/poster panels are not mistaken for the page edge.
- **Coverage-aware privacy gate**: the gate estimates detected vs. total content area. A page where most content was never detected is marked `[REVIEW]` and dropped rather than passing — so "nothing detected" can never read as "safe". It also checks long digit sequences (VAT/account numbers), not just word tokens.

## Replacement images from a folder (recommended over procedural art)
By default, figures/logos are replaced with procedurally generated art. For
realistic results, point the pipeline at a folder of safe images (synthetic,
royalty-free, or owned) and they will be used instead:

```bash
python run_demo.py input.jpg -o out --images /path/to/replacement_images
```
```python
Pipeline(config=Config(replacement_dir="/path/to/replacement_images")).run("input.jpg", "out")
```
Optional subfolders let you match content type; otherwise all images in the root are used:
```
replacement_images/
  logos/     # used for logo elements   (fit "contain", never cropped)
  figures/   # used for figure/chart/illustration elements
  photos/    # used for photos / full-bleed background illustrations
  *.jpg|png  # fallback pool if a subfolder is absent
```
Selection picks among the closest aspect-ratio matches (randomised so the
verify-and-retry loop can choose a different image), then cover-fits photos /
contain-fits logos to the target box. If the folder is missing or empty, the
pipeline falls back to procedural generation. Each element's IDR records whether
its replacement came from the `library` or was `procedural`.

