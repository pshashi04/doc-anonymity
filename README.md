# docskin — layout-preserving document anonymiser

**Input:** a jpg/png of a document (tight crop *or* placed in a scene).
**Output:** a synthetic look-alike document with all real content replaced —
gibberish/typed-fake text, **re-rendered table cells**, and **fake brand marks**
in place of real logos/figures — plus exact COCO + IDR labels, and a privacy +
trademark gate that guarantees no real text or mark survived.

## Pipeline (image in → synthetic doc out)
1. **ingest** — load image
2. **detect_doc** — **segment** the page off its background (bright-page prior + GrabCut), then rectify it: a **4-point homography** for a planar page, or a **Coons-patch grid dewarp** for a *warped* (curled/folded) page; graceful identity for tight crops. The document **mask + transform** are kept so the re-skinned page can be pasted back into the *exact* original region.
3. **analyze** — OCR → IDR; **Table Transformer** builds table→row→cell→word trees; **DocLayout-YOLO** finds figures/logos. Words claimed by a cell or a replaced figure/logo are pulled out of the free-text grouping. Remaining words become text lines. Font/size/colour estimated per box.
4. **plan** — per token: typed fake (date/email/currency/id/…) else char-class-preserving gibberish; table cells planned the same way; logos get a fake company name; figures are flagged for the synthesizer
5. **synthesize** — inpaint original ink/graphics, then: re-render text lines + cells with matched font/colour; paint a procedural brand mark into each logo; regenerate each figure (Stable Diffusion inpainting, palette/size preserved)
6. **composite** — warp the re-skinned page back into the original scene through the saved `PageTransform` (inverse homography for planar, inverse grid remap for warped) and feather-blend it inside the document mask so it fills the exact region (optional)
7. **degrade** — scan-like domain randomisation (Augraphy if installed, else CV fallback)
8. **annotate** — export COCO (incl. table/cell grid indices + figure/logo) + scrubbed IDR
9. **verify** — re-OCR output (**no real token survives**) **and** pHash-compare every replaced figure/logo against the original (**trademark gate**); **drop-on-doubt** with reseed-and-retry

Everything flows through the **IDR** (`docskin/idr.py`). `original` content is
transient and scrubbed before any file is written.

## Install
```bash
# core (always) — Python 3.10+
sudo apt-get install -y tesseract-ocr fonts-dejavu-core      # OCR engine + fonts
pip install -r requirements.txt

# model-first structure recognition + figure/logo replacement (GPU recommended)
pip install torch --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements-models.txt
```
Weights download on first run (Table Transformer, DocLayout-YOLO, SD-2-inpaint).
No GPU? Use `--device cpu` (slow for diffusion) or `--figure-backend procedural`.
**Full step-by-step setup + verification is in [RUNBOOK.md](RUNBOOK.md).**

## Run
```bash
python run_demo.py path/to/document.jpg            # prompts for a path if omitted
python -m docskin.cli input.png -o out             # same, scriptable
# lighter subsets:
python run_demo.py doc.png --figure-backend procedural        # no diffusion
python run_demo.py doc.png --no-tables --no-figures           # text only
python run_demo.py photo.jpg                                  # page on a background: auto segment + dewarp
python run_demo.py doc.png --no-segment --no-dewarp           # legacy contour-quad detection only
```
```python
from docskin import Pipeline, Config
res = Pipeline(config=Config(figure_backend="procedural")).run("input.png", "out")
print(res.verify_report.summary(), "dropped:", res.dropped)
```
Key `Config` knobs: `tables`, `figures`, `logos`, `figure_backend`
(`"diffusion"|"procedural"`), `device`, `trademark_phash_min_hamming`,
`segment_document`, `dewarp_warped`, `dewarp_curvature_thresh`,
`composite_feather_px`, and the model checkpoint ids.

## Outputs
- `<id>_synthetic.png` — clean rectified re-skinned page (the training image)
- `<id>_synthetic_scene.png` — re-skinned page composited back into the scene
- `<id>_labels_coco.json` — COCO boxes per element (text_line/word/**table/cell** with `row_index`/`col_index`/spans/`is_header`, **figure/logo**, …)
- `<id>_idr.json` — full IDR, **scrubbed** of original content

## Adapters — swap any model without touching the pipeline
| Concern | Backend now | Swap (same interface) |
|---|---|---|
| OCR | Tesseract (`adapters/ocr_tesseract.py`) | Surya / PaddleOCR behind `OCRAdapter` |
| Tables | **Table Transformer** (`adapters/table_tatr.py`) | any `TableAdapter` (PP-Structure, …) |
| Figures / logos | **DocLayout-YOLO** (`adapters/layout_doclayout.py`) | any `LayoutAdapter` |
| Figure synthesis | **SD-2 inpaint** / procedural (`generators/figure_gen.py`) | any `FigureSynth` (SDXL, Kandinsky, …) |
| Doc detection / dewarp | segmentation + Coons-grid dewarp (`dewarp.py`) | learned page seg / dewarp behind `DewarpAdapter` (DocTr++/GeoTr, DewarpNet) |
| Font match | serif/sans heuristic + metric fit | font-ID model + glyph-style transfer |
| Text synthesis | inpaint + font render | diffusion scene-text-editing (TextDiffuser/AnyText) |

## Known limitations
- Logo replacement is a procedural brand mark (diffusion is unreliable for clean logos/text); figures use diffusion inpainting.
- Cell text uses the page OCR words assigned by overlap; a per-cell OCR pass would tighten very dense tables.
- Inpainting can leave faint ghosting on textured ink; the diffusion text path (later phase) removes this.
- Segmentation assumes the page is the **light/paper** region against a different background; a document on a same-coloured surface (e.g. white sheet on a white desk) may read as a tight crop. The bright-page prior + crop-vs-scene test fall back to identity in that case rather than mis-cropping.
- The classical Coons-grid dewarp removes page-boundary curl (the dominant single/double-axis warp). Heavy creasing or local folds need the learned `DewarpAdapter` swap (DocTr++/GeoTr backward-map).

## Offline tests (no models)
- `python tests/test_offline.py` exercises the deterministic re-skin path
  end-to-end (IDR → plan → synthesize → annotate → pHash) with
  `figure_backend="procedural"`.
- `python tests/test_dewarp.py` exercises the geometry path: it synthesises a
  document on a cluttered background (planar and curled) and checks that
  detect_doc segments it, picks the right rectifier (perspective vs grid
  dewarp), and that a re-skinned page composites back into the **exact** region
  (mask-confined, no background bleed).

Both run with just opencv/pillow/numpy/scipy — no torch/tesseract.
