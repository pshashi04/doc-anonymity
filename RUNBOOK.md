# docskin — Execution & Verification Runbook (model-first)

This is the step-by-step guide to run and verify the new **table structure
recognition** and **logo/figure replacement** on a GPU machine. It was written
because the development machine only has Python 3.6 (which cannot run the project
at all), so all execution happens here.

---

## 0. What changed (verify these features)
- **Document-on-background segmentation + warped-page dewarp** *(new)* — the
  detect stage now **segments** the page off its background (bright-page prior +
  GrabCut) and rectifies it with the right tool: a **4-point homography** for a
  planar page, or a **Coons-patch grid dewarp** (`cv2.remap`) for a *warped*
  (curled/folded) page. The document **mask + `PageTransform`** are carried to
  compositing so the re-skinned page is pasted back into the **exact** region it
  occupied (inverse homography or inverse grid remap, feather-blended inside the
  mask). Tight crops still pass through as identity. All classical (opencv +
  numpy + scipy); a learned model (DocTr++/GeoTr/DewarpNet) plugs in behind
  `adapters/dewarp_base.DewarpAdapter`. See §3a and §6f.
- **Tables** — `microsoft/table-transformer-detection` + `-structure-recognition`
  find tables and their row/column/header/spanning-cell structure. The page OCR
  words are assigned into cells, so each **cell** is re-rendered individually with
  its own typed-fake/gibberish. IDR/COCO gain `table` → `row` → `cell` with
  `row_index`/`col_index`/`row_span`/`col_span`/`is_header`.
- **Logos/Figures** — `DocLayout-YOLO` detects `figure` regions; a heuristic splits
  **logo** vs **figure**. Logos are replaced with a procedural **brand mark**
  (emblem + monogram + fake company name); figures are regenerated with
  **Stable Diffusion 2 inpainting** (palette/size preserved). A **pHash trademark
  gate** in `verify` rejects any replacement too similar to the original.

---

## 1. Prerequisites
| Item | Recommended |
|---|---|
| OS | Linux (Ubuntu 22.04) or Windows 11 |
| Python | **3.10 or 3.11** (3.12 OK) — *not* 3.6 |
| GPU | NVIDIA, **≥ 8 GB VRAM** (SD-2 inpaint fits in ~6 GB fp16); more is better |
| CUDA | Driver supporting the torch CUDA build you install (e.g. cu121) |
| Disk | ~8 GB free for model weights + caches |
| Internet | First run downloads weights from HuggingFace |

CPU-only works but diffusion is very slow — use `--figure-backend procedural`.

---

## 2. Setup

### 2a. System packages (OCR engine + fonts)
The OCR backend is still Tesseract (pluggable; unchanged by this work).
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y tesseract-ocr fonts-dejavu-core
```
```powershell
# Windows: install the UB-Mannheim Tesseract build, then ensure it's on PATH
winget install -e --id UB-Mannheim.TesseractOCR
# If pytesseract can't find it, set in Python: pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

### 2b. Python environment
```bash
cd docskin_phase1
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
python -m pip install -U pip
```

### 2c. Core libs (always)
```bash
pip install -r requirements.txt
```

### 2d. Model stack (GPU)
Install torch matching your CUDA **first**, then the rest:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick your CUDA
pip install -r requirements-models.txt
```
Verify the GPU is visible:
```bash
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Smoke test (no models, ~2 seconds)
Confirms the deterministic core (IDR → plan → synthesize → annotate → pHash gate)
is wired correctly. Needs only the core libs from 2c.
```bash
python tests/test_offline.py
```
**Expected:** a final line like
```
OK  cells=12  logo_phash=<n>  figure_phash=<m>  company='Brindletech'
PASS tests/test_offline.py
```
Any `AssertionError` here is a logic regression — stop and report it before running
the model path.

### 3a. Geometry smoke test (segmentation + dewarp, no models, ~2 seconds)
Confirms the new detect/segment/dewarp/composite path. Needs only the core libs.
```bash
python tests/test_dewarp.py
```
**Expected:** three `OK` lines then `PASS`, e.g.
```
OK  planar      kind=perspective warped=False seg_iou=0.98 rt_iou=0.98 precision=1.00 page=572x724
OK  warped      kind=grid        warped=True  seg_iou=1.00 rt_iou=0.99 precision=1.00 page=625x780
OK  tight-crop  kind=identity   (no spurious scene/dewarp)
PASS tests/test_dewarp.py
```
`seg_iou` = segmentation vs ground-truth page; `rt_iou`/`precision` = a re-skinned
page composited back lands in the **exact** original region (precision ≈ 1.0 means
no bleed onto the background). A warped page must select `kind=grid`.

---

## 4. Run the full pipeline on a real document
```bash
# easiest: positional image path (prompts if omitted)
python run_demo.py /path/to/document.jpg

# scriptable equivalent
python -m docskin.cli /path/to/document.jpg -o out
```
**First run** downloads weights (Table Transformer ~115 MB×2, DocLayout-YOLO
~100 MB, SD-2-inpaint ~5 GB) into the HuggingFace cache
(`~/.cache/huggingface`, or `%USERPROFILE%\.cache\huggingface` on Windows).
Subsequent runs are fast.

### Flags (run_demo.py and cli.py share these)
| Flag | Effect |
|---|---|
| `-o, --out DIR` | output directory (demo default `demo_out`, cli default `out`) |
| `--device {auto,cpu,cuda}` | inference device (default `auto`) |
| `--figure-backend {diffusion,procedural,folder}` | figure engine (default `diffusion`) |
| `--figure-folder DIR` | folder of replacement images — required when `--figure-backend folder` |
| `--no-tables` | skip Table Transformer (tables fall back to text lines) |
| `--no-figures` | skip figure **and** logo replacement |
| `--no-degrade` | skip scan-like degradation |
| `--no-verify` | skip the privacy/trademark gate (not recommended) |
| `--no-scene` | don't re-composite into the original scene |
| `--no-segment` | skip page segmentation; use the legacy contour-quad detection only |
| `--no-dewarp` | skip the warped-page grid dewarp (perspective rectify only) |

Recommended **first real run** (fast, no 5 GB download), to validate structure
before pulling diffusion weights:
```bash
python run_demo.py /path/to/document.jpg --figure-backend procedural
```
Then the full quality run:
```bash
python run_demo.py /path/to/document.jpg            # diffusion figures
```

---

## 5. Outputs (in the `-o` directory)
| File | What it is |
|---|---|
| `<id>_synthetic.png` | clean rectified re-skinned page — the training image |
| `<id>_synthetic_scene.png` | re-skinned page warped back into the scene (only if input was a scene) |
| `<id>_labels_coco.json` | COCO boxes: `text_line/word/table/cell/figure/logo/...` with grid + reading order |
| `<id>_idr.json` | full IDR, **scrubbed** of all original content |

The console prints the gate summary, e.g.:
```
[PASS] privacy gate — original tokens: 84, leaked: 0, figure/logo checks: 2, too-similar: 0
outputs in: demo_out -> ['demo_idr.json', 'demo_labels_coco.json', 'demo_synthetic.png']
```
`dropped` / `DROPPED:` means it failed the gate after all retries and shipped no
labels (drop-on-doubt).

---

## 6. Feature verification checklist

### 6a. Tables — open `<id>_synthetic.png`
- The table grid is preserved; **each cell holds new fake text** that fits its
  box (numbers stay numeric, headers stay bold). No real cell values remain.
- Programmatic check on the COCO file:
```python
import json, collections
c = json.load(open("demo_out/demo_labels_coco.json"))
cat = {x["id"]: x["name"] for x in c["categories"]}
n = collections.Counter(cat[a["category_id"]] for a in c["annotations"])
print(n)                                   # expect table>=1, cell>=1, figure/logo as present
cells = [a for a in c["annotations"] if cat[a["category_id"]] == "cell"]
assert cells and all("row_index" in a and "col_index" in a for a in cells)
assert any(a.get("is_header") for a in cells)
print("cells:", len(cells), "headers:", sum(a.get("is_header", False) for a in cells))
```

### 6b. Logos — in `<id>_synthetic.png`
- The original logo is gone; in its place is a coloured emblem with a monogram and
  a **made-up company name** (e.g. “Brindletech”), keeping the original palette.
- COCO has a `logo` annotation whose `text` is the fake company name.

### 6c. Figures — in `<id>_synthetic.png`
- The original figure/photo is replaced by a generated image of the same size and
  rough palette (diffusion) or an abstract placeholder (procedural).
- COCO has a `figure` annotation at the same box.

### 6d. Privacy + trademark gate
- Console summary shows `leaked: 0` and `too-similar: 0`.
- To prove the gate bites, set a punishing threshold and confirm it retries/drops:
```bash
python -m docskin.cli doc.jpg -o out_strict   # then in Python:
# Config(trademark_phash_min_hamming=64) forces every replacement to be flagged
```
```python
from docskin import Pipeline, Config
r = Pipeline(config=Config(trademark_phash_min_hamming=64)).run("doc.jpg", "out_strict")
print(r.verify_report.summary(), "dropped:", r.dropped)   # expect FAIL + dropped True
```

### 6f. Document-on-background + warped pages
Run on a **photo of a document on a desk/table** (not a tight scan):
```bash
python run_demo.py /path/to/photo_of_document.jpg --figure-backend procedural
```
- `<id>_synthetic.png` is a **flat, upright** page — the background is gone and any
  curl is straightened (text rows run horizontally).
- `<id>_synthetic_scene.png` shows the re-skinned page pasted back into the photo,
  filling the **exact** region the original document occupied (curved edges and
  all), with the surrounding background untouched.
- Inspect the chosen geometry from the scrubbed IDR:
```python
import json
d = json.load(open("demo_out/<id>_idr.json"))
print(d["is_scene"], d["meta"]["dewarp"])   # e.g. True {'method': 'grid', 'is_warped': True, ...}
```
  `method` is `perspective` for a planar page, `grid` for a warped one, `identity`
  for a tight crop. Force perspective-only with `--no-dewarp`, or the legacy
  contour-quad detector with `--no-segment`.

### 6e. No real content leaks to disk
```bash
# the scrubbed IDR must not contain any recognizable original string
grep -i "<a real name/number you can see on the input>" demo_out/demo_idr.json || echo "clean"
```

---

## 7. Tuning (`docskin/config.py` → `Config(...)`)
| Field | Default | Use |
|---|---|---|
| `tables` / `figures` / `logos` | `True` | feature toggles |
| `segment_document` | `True` | segment the page off its background (scenes); `False` = legacy contour quad |
| `dewarp_warped` | `True` | rectify curled/folded pages with the Coons grid remap |
| `dewarp_curvature_thresh` | `0.012` | boundary curl (fraction of page diagonal) above which the grid dewarp engages; lower = more eager to dewarp |
| `composite_feather_px` | `3` | edge feather (px) when pasting the page back into the scene |
| `figure_backend` | `"diffusion"` | `"procedural"` to skip SD entirely; `"folder"` to pick from your own images |
| `figure_folder` | `""` | path to a folder of jpg/png images — used when `figure_backend="folder"` |
| `device` | `"auto"` | force `"cpu"` / `"cuda"` |
| `table_detect_conf` / `table_struct_conf` | `0.6` / `0.5` | raise to cut false tables / lower to catch faint ones |
| `layout_conf` | `0.25` | figure detector confidence |
| `trademark_phash_min_hamming` | `10` | higher = stricter “must differ” gate (0–64) |
| `max_attempts` | `5` | reseed-and-retry budget before drop-on-doubt |
| model ids | see file | swap checkpoints without code changes |

Programmatic use:
```python
from docskin import Pipeline, Config
cfg = Config(figure_backend="diffusion", device="cuda", trademark_phash_min_hamming=12)
res = Pipeline(config=cfg).run("input.jpg", "out", doc_id="sample")
print(res.verify_report.summary(), "dropped:", res.dropped)
```

---

## 8. Troubleshooting
| Symptom | Fix |
|---|---|
| `RuntimeError: ... needs torch + transformers + timm` | `pip install -r requirements-models.txt` (model libs missing) |
| `RuntimeError: DiffusionFigureSynth needs torch + diffusers` | install the model stack, or use `--figure-backend procedural` |
| `RuntimeError: DocLayoutYOLOAdapter needs doclayout-yolo ...` | `pip install doclayout-yolo huggingface_hub` |
| `pytesseract ... tesseract is not installed` | install Tesseract (2a) and ensure it’s on PATH |
| CUDA out of memory (diffusion) | `--figure-backend procedural`, or `--device cpu`, or free VRAM |
| Tables not detected | lower `table_detect_conf`; ensure the page is reasonably high-res/rectified |
| Page on a background not segmented (treated as a crop) | the page must be the lighter region vs the background; for same-colour surfaces use `--no-segment` (legacy quad) or pre-crop |
| Warped page not dewarped (rectified flat-but-skewed) | lower `dewarp_curvature_thresh` (e.g. `0.008`); ensure the whole page outline is visible so its boundary curves can be traced |
| Re-composited page bleeds past the document edge | raise `composite_feather_px` slightly, or check the segmentation mask in the IDR `meta` |
| `ModuleNotFoundError: scipy` | `pip install -r requirements.txt` (scipy backs the grid-dewarp inverse map) |
| Logos misclassified as figures (or vice-versa) | tune the heuristic in `stages/structure.py::classify_region` |
| Slow first run | one-time weight download; cached afterwards |
| Want fully offline | pre-download weights, set `HF_HUB_OFFLINE=1` |

---

## 9. Architecture pointers (for swaps/extension)
- Detection / segmentation / dewarp: `dewarp.py` (classical engine: `segment_document`,
  `mask_to_corners`, `boundary_curves`, `rectify_perspective`, `rectify_grid`,
  `PageTransform`) ← `stages/detect_doc.py` (orchestration) and `stages/composite.py`
  (reinsertion). Learned swap behind `adapters/dewarp_base.DewarpAdapter`
  (DocTr++/GeoTr backward-map, DewarpNet, U-Net page seg) — pass it as
  `Pipeline(dewarp_adapter=...)`.
- Tables: `adapters/table_base.py` (interface) ← `adapters/table_tatr.py` (TATR).
- Layout: `adapters/layout_base.py` ← `adapters/layout_doclayout.py`.
- Figure synth: `generators/figure_gen.py` (`FigureSynth`, diffusion + procedural).
- Logo render: `generators/logo_gen.py`. Fake company names: `generators/field_types.py::generate_company`.
- Structure post-processing & word→cell assignment: `stages/structure.py`.
- Orchestration: `stages/analyze.py` (build IDR), `pipeline.py` (lazy adapter wiring).
- Trademark gate: `utils/phash.py` + `stages/verify.py`.

Any backend can be swapped by implementing the matching `*Adapter` / `FigureSynth`
and passing it to `Pipeline(...)` — no pipeline changes required.

---

## 10. Model weights — auto-download details

All weights download automatically on first use via HuggingFace Hub. Nothing needs
to be downloaded manually before running.

| Package | What downloads | Where it's triggered | Approx size |
|---|---|---|---|
| `transformers` + `timm` | `microsoft/table-transformer-detection` | `TableTransformerAdapter._ensure()` on first `detect()` call | ~115 MB |
| `transformers` + `timm` | `microsoft/table-transformer-structure-recognition` | same `_ensure()` call | ~115 MB |
| `huggingface_hub` + `doclayout-yolo` | `juliozhao/DocLayout-YOLO-DocStructBench` (via `hf_hub_download`) | `DocLayoutYOLOAdapter._ensure()` on first `detect()` call | ~100 MB |
| `diffusers` + `accelerate` | `stabilityai/stable-diffusion-2-inpainting` (fp16) | `DiffusionFigureSynth._ensure()` on first `generate()` call | ~5 GB |

**Cache location:** `~/.cache/huggingface/hub/` (Linux/macOS) or
`%USERPROFILE%\.cache\huggingface\hub\` (Windows). Subsequent runs are instant —
no network required once cached.

**Skip large downloads during initial testing:**
- `--no-tables` → skips both TATR downloads (~230 MB)
- `--figure-backend procedural` → skips the SD-2 inpainting download (~5 GB)

So the recommended first run (see §4) is intentionally:
```bash
python run_demo.py /path/to/document.jpg --figure-backend procedural
```
which only downloads the TATR models + DocLayout-YOLO (~330 MB total). Pull
diffusion weights only once you've validated the structure output.

**Pre-download everything before going offline:**
```bash
python -c "
from docskin.adapters.table_tatr import TableTransformerAdapter
from docskin.adapters.layout_doclayout import DocLayoutYOLOAdapter
TableTransformerAdapter()._ensure()
DocLayoutYOLOAdapter()._ensure()
"
# diffusion weights (large — only if you need figure replacement):
python -c "
import torch
from diffusers import AutoPipelineForInpainting
AutoPipelineForInpainting.from_pretrained(
    'stabilityai/stable-diffusion-2-inpainting',
    torch_dtype=torch.float16)
"
```
Then set `HF_HUB_OFFLINE=1` to prevent any network calls afterward.



