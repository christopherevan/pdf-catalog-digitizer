# Catalog Digitizer

Desktop ETL tool for turning supplier PDF catalogs into structured data ready
for import into the Laravel ERP catalog schema
([2026_07_19_000515_create_catalog_tables.php](2026_07_19_000515_create_catalog_tables.php)).

Instead of copying data out of PDFs by hand, you annotate each product's
elements on the page (images, drawings, tables, text), and the tool crops,
cleans, OCRs, extracts and organizes everything into an import-ready folder
per product.

Built with **Python + PySide6 + PyMuPDF + OpenCV + Pillow + pdfplumber**
(PaddleOCR / Tesseract optional for scanned pages).

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py                # or: python main.py catalog.pdf
python main.py catalog.pdf --auto --process   # full headless auto-digitize + export
```

The PDF's own text layer is always tried first, which covers digitally
produced supplier catalogs. **RapidOCR** (light ONNX models, installed with
the requirements) handles scanned pages and unmapped-font recovery out of
the box; for stronger OCR you can optionally add:

```bash
pip install paddlepaddle paddleocr    # preferred when present
pip install pytesseract               # needs the Tesseract binary on PATH
```

### Extraction modes (Settings)

- **Pure OCR** *(default)* — tables and text are read from the rendered
  page pixels in a single OCR pass per region. Table geometry uses a
  3-tier [SPARTAN](#references)-inspired cascade: PDF vector ruling lines first, then
  OpenCV morphological grid / horizontal-rule / shaded-band detection
  (unlocking scanned and rasterized tables), and finally vertical
  whitespace projection (alignment-agnostic column detection for
  borderless and right-aligned numeric tables). Dark-background header
  cells (e.g. white-on-red bars) that whole-table OCR misses are
  individually inverted and re-read. Immune to every text-layer
  pathology: broken fonts, silently dropped characters, and phantom
  duplicate rows caused by double text layers. This is the right mode
  for messy supplier catalogs.
- **Hybrid** — byte-exact text layer wherever fonts are healthy, with
  font-forensics-driven OCR recovery only for broken cells/lines. Best
  fidelity on cleanly produced PDFs.

### GPU acceleration

RapidOCR automatically runs on the GPU when a GPU-capable onnxruntime is
installed — on Windows any DirectX-12 card works:

```bash
pip uninstall -y onnxruntime
pip install onnxruntime-directml
```

(NVIDIA CUDA: `onnxruntime-gpu` instead.) No configuration needed; the app
detects the provider and falls back to CPU. Pure-OCR mode is also
inherently faster than per-cell recovery: one OCR pass per table instead
of one call per broken cell.

### OCR input preparation

Inputs are born-digital vector renders, so no scan-style cleanup
(binarization, denoise, deskew) is applied — it would only destroy the
anti-aliasing gradients the recognition models rely on. What each OCR
input does get: a fresh render at **≥600 DPI**, a white margin so glyphs
never touch the image edge, and automatic inversion of dark-background
crops (white-on-red table headers become dark-on-light).

**Line reassembly.** Resolution only fixes *recognition*. The *detector* is a
separate stage with its own failure modes: it splits a wide heading into two
overlapping boxes (garbling a character at the seam), returns boxes out of
reading order, and sometimes crops a leading bullet just outside the box. So
detected boxes are grouped into printed lines by vertical overlap, ordered
top-to-bottom and left-to-right, and each merged line is re-read from its own
pixels. That turns

```
Benefits / Product Features and Functional E / -Easy to cleanflat surface
```

into `Product Features and Functional Benefits` + `- Easy to clean flat surface`.

The 600 DPI floor is measured, not guessed. On a real catalog page, 300 DPI
lost the spaces inside long lines (`Standardbelt`, `customerservice`) while
600 DPI read all of them correctly **at no extra time cost**. The reason is
subtle: RapidOCR downscales the image to `max_side_len` (2000 px) before
*detection*, so detection cost is flat — but *recognition* crops each text
line from the full-resolution render, and that is where word spacing is won
or lost. Tuning the detector's own parameters (`det_limit_side_len`,
`unclip_ratio`, `box_thresh`, `text_score`, a wider `rec_img_shape`) also
fixed the 300 DPI case, but added nothing on top of 600 DPI while costing
~3× the time — so the DPI floor is the setting that matters.

### Unmapped fonts (`(cid:123)` and shifted-alphabet gibberish)

Some catalogs embed subsetted fonts without a ToUnicode map. Their text
layer decodes to noise even though the page *looks* fine — either
`(cid:53)(cid:22)…` placeholders or printable-but-shifted garbage like
`7YVK\J[…` ("Product…" with every character off by a constant).

Text regions are handled per line: garbled lines are OCR'd from their own
raster while clean neighbors keep their exact text-layer content.

Tables go further, because broken fonts also corrupt cells in ways text
heuristics can't see — silently dropped characters (a value simply
missing), scrambled interleaving (`BI lue hite Gray` for
"Blue / White / Gray"), or short shifted cells (`,_JLSSLU[` for
"Excellent"). The extractor therefore runs **font forensics**: every
embedded font is judged on its aggregate output across the whole page, and
any cell containing even one character from a broken font — plus every
*empty* cell, since "empty" can mean "dropped" — is re-read by OCR-ing
that cell's raster at ≥400 DPI. Cells set purely in healthy fonts keep
their exact text-layer values. Anything still unreadable is blanked
instead of polluting the output, and the asset's tooltip /
`metadata.json` carries the counts and the offending font names.

Every table and text annotation also always exports a **reference PNG** of
its region (`tables/technical.png`, `ocr/description.png`) so the original
pixels are one click away for verification or manual entry.

## Glued-word repair (automatic, no LLM needed)

OCR of catalogs with broken fonts often loses spaces between words
(`Standardbelt`, `Pleasecontactwithcustomerservice`, `25,4mm`). A
dictionary-based segmenter fixes this **deterministically and offline** —
and it is *inherently* data-safe because it only ever inserts spaces, so no
digit, unit or code can change. It runs on every export by default,
independently of the LLM stage.

It won't touch ALL-CAPS codes (`POM`, `FDA`, `MP80C`) or real words. Real
word-frequency data decides what is a genuine word, so domain terms like
`Acetal`, `Infeed`, `airflow`, `Stackers` and `Takeaway` are never taken
apart — the naive approach turns `Acetal` into "Ace tal". Add your own brand
terms via **Settings → Protected words**.

### Fixing an export you already produced

To repair a catalog you've already processed — without re-running OCR:

```bash
python tools/fix_export_spacing.py <export_dir> --dry-run   # preview
python tools/fix_export_spacing.py <export_dir>             # apply
```

It repairs `metadata.json`, `import_manifest.json` and `ocr/*.txt` in place,
leaving `.bak` copies. Options: `--all` also repairs feature/part values,
`--protect Foo,Bar` adds brand terms, `--skip-txt` leaves text files alone,
`--no-backup` skips backups. Translations are never touched (the dictionary
is English).

## Optional: local LLM proofread + translate (Ollama)

A local LLM stage can clean OCR spacing and translate descriptions — all
offline via [Ollama](https://ollama.com), no data leaves the machine.

```bash
# after installing Ollama:
ollama pull qwen2.5:3b      # default; fits a 2 GB GPU
# ollama pull qwen2.5:7b    # better translations, needs ~6 GB VRAM
```

Enable it in **File → Settings → Enable local LLM stage**, then use
**Test Ollama connection** to confirm it's reachable (the button loads the
model once and reports whether it's running on GPU or CPU).

**Pick a model that fits your VRAM.** A 7B model needs ~5 GB and will run
almost entirely on CPU on a small card (a 2 GB GTX 1050 offloads only ~4% of
it). `qwen2.5:3b` (~1.9 GB) is the default because it gets real GPU offload
on 2 GB while keeping good translation quality; `qwen2.5:1.5b` fits entirely
in 2 GB (fastest, rougher translations). Set the tag under Settings → LLM
model.

Two independent operations, with deliberately different safety guarantees:

- **Proofread / spacing** — fixes OCR artifacts like `MicroPitchModular` →
  `Micro Pitch Modular` and `0.315inch` → `0.315 inch`. It is *provably
  non-destructive*: a proofread line is accepted only if it is
  character-identical to the original once all whitespace is removed. The
  check runs **per line**, so if the model alters one line beyond spacing
  (e.g. helpfully inserting a colon), only that line falls back to the
  original — every correctly re-spaced line is kept. Digits, units and codes
  can never change, so `2750 - 188` and `-40 / +200` are safe, and the whole
  result is guaranteed to have the same characters as the input. Because of
  that guarantee it's safe even on feature values (scope *"All incl. feature
  values"*); the default scope is prose only.
- **Translate** — renders the **description** into one or more locales
  (e.g. `id` for Indonesian). Because translation necessarily changes
  characters, the whitespace guard is impossible, so it is applied **only to
  prose** (description) and **never to feature/part values**, which are
  queryable EAV data. English stays in the base tables as the fallback;
  translations export as `catalog_translations` rows `(locale, field,
  value)`.

The stage is fully optional and fault-tolerant: if Ollama is down, the model
isn't pulled, or a request fails, processing continues and the LLM step is
simply skipped (you're warned before a run).

**GPU note:** Ollama uses its own CUDA/ROCm runner, *separate* from the
DirectML path the OCR uses. If that runner is incompatible with your driver
(e.g. `CUDA error: ... unsupported toolchain`), the app detects the failure
on the first call and transparently falls back to CPU for the rest of the
session — slower, but it works. Update your GPU driver to restore GPU speed.

## Workflow

1. **Open PDF** (`Ctrl+O`) — thumbnail sidebar, zoom (mouse wheel; the page
   re-renders at up to 6× so deep zoom stays sharp), pan (`P`), page
   navigation (`PgUp`/`PgDn`).
2. **Create a product** (`Ctrl+N`) — or just start drawing; a product is
   created on the fly. Products live in the **Review Queue** dock.
3. **Annotate (automatic or manual)** — hit **Auto-Detect Page** (`Ctrl+D`),
   **Edit → Auto-Detect Tables Only** (`Ctrl+Shift+D`), or **Edit →
   Auto-Detect Page Range…** (`Ctrl+Alt+D` — scans a page range or the
   entire catalog, skips covers/TOCs/engineering guides, and pairs 2-page
   Hero + Datasheet spreads into single products). Review/toggle the live dashed
   preview overlays, adjust any role, and click **Add Selected** (with
   one-click *Create new product* support). Right-click any annotation
   directly on the PDF canvas to change its role, extract/import a table,
   or delete it. You can also draw manually at any time — pick a *role* in
   the toolbar, then:
   - `R` — rectangle selection (tables, text blocks, straight crops)
   - `L` — freehand lasso (circle a product photo like on paper; everything
     outside the outline is whitened)
   Each annotation becomes an **asset of the current product**. A product can
   span any number of pages — just keep annotating on other pages.
   Drawing (or auto-detecting) a *Title* or *Description* annotation instantly
   autofills the product form from the PDF text layer (garbled lines filtered
   out).
   The **description field is derived**: all Description annotations are
   concatenated in reading order (page, top-to-bottom), and processing
   refreshes it with the final OCR text — so to change the description,
   add/remove Description annotations rather than editing the field while
   annotations exist.
4. **Map tables to the database** — right-click a table asset (in the asset
   list or directly on the PDF canvas):
   - *Extract table now* — preview what the table engine found
   - *Import table → Product features* — name/value specs shared by every
     part (`catalog_features` + `catalog_product_features`)
   - *Import table → Parts* — per-SKU variants (`catalog_parts` +
     `catalog_attribute_groups` + `catalog_part_attributes`). Use
     **Transpose** for the common layout where attributes are rows and
     variants (PP / POM…) are columns, and **Merge multi-row header**
     (auto-detected) for grouped parent/unit headers like `Strength` /
     `N/mm` + `lb/ft`.
5. **Process** (`Ctrl+P` current product, `Ctrl+E` everything) — crops at
   300 DPI, applies the lasso mask, trims white borders, resizes onto a
   uniform canvas, saves PNG/JPEG, extracts tables to CSV, writes OCR text,
   and generates `metadata.json` per product.
6. **Review & sign off (Review by Exception)** — the Review Queue tracks
   every product through `pending → annotated → processed → complete`,
   automatically flagging incomplete or suspect products (missing title,
   garbled title font, missing photo/tables, extraction errors, unusual page
   span) with an amber `⚠` badge and tooltip. Pick **⚠ Needs review** in the
   queue filter to inspect only flagged items, adjust any rectangle directly
   by dragging its 8 resize handles or body in Pan mode (`P`), and hit
   **Mark Complete** to sign off.
7. **Save the project** (`Ctrl+S`, `*.catproj.json`) any time and resume later.

## Export layout

```
<catalog>_export/
    import_manifest.json          ← one file for the Laravel importer
    ec254_gt_friction_top/
        images/hero.png           (first product image; then alternate.png …)
        drawings/drawing.png
        tables/technical.csv      (spec tables; dimension tables → dimensions.csv)
        tables/technical.png      (reference crop of the table region)
        ocr/title.txt, description.txt …
        ocr/title.png …           (reference crops of the text regions)
        pages/page_164.png …      (whole source page(s) the product spans)
        pages/pages.pdf           (exact vector copy of those pages)
        metadata.json
```

## Database mapping

| Tool concept | Catalog schema target |
|---|---|
| Product title / description / category / source URL / external id | `catalog_products` columns |
| Category breadcrumb | `catalog_products.category_path`, resolved to your taxonomy via `catalog_category_type_map` |
| Features (name/value) | `catalog_features` (per supplier, by name) + `catalog_product_features.value` |
| Parts + attributes | `catalog_parts` + `catalog_attribute_groups` + `catalog_part_attributes` |
| Part identity | deterministic `source_key` (`supplier:product:variant`) so re-imports never duplicate; `part_number_source` = `supplier` or `none` |
| Images / drawings / source pages | `assets[]` entries for the `catalog_products.assets` JSON column, tagged by `kind` (`product_image`, `technical_drawing`, `catalog_page`) |
| Certifications text | feature `Approved` |
| Feature list bullets | `metadata.feature_bullets` (marketing copy, not EAV) |
| Description translations | `catalog_translations` rows `(locale, field, value)`; English omitted (base-table fallback) |

The two table roles map to the schema's two deliberately-separate EAV
branches: **Specification Table** → product-level features, **Dimension
Table** → per-SKU part attributes. Every `metadata.json` embeds a
`db_mapping` block documenting this for the importer.

## Settings & Supplier Profiles (File → Settings)

Supplier name (scopes exports), export folder, crop/OCR DPI, output image
max size + uniform-square padding, PNG/JPEG, white-trim threshold and margin,
**auto corner-logo removal** on rectangular product photos, OCR engine
preference (`auto` = text layer → PaddleOCR → RapidOCR → Tesseract;
`text-only` disables OCR entirely), and reusable **Supplier Profiles**
(`Import / Export Supplier Profile…` + CLI `--profile <file.profile.json>`)
storing per-supplier `protected_words`, `skip_page_patterns`, and
`skip_table_patterns`.

## Verify the install

```bash
python tests/smoke_test.py
python tests/test_spartan.py
```

Generates synthetic catalog pages, runs the full annotate → process →
export pipeline, SPARTAN table/layout heuristics, interactive handle math,
review-by-exception filters, and an offscreen UI boot.

## Current limitations

- Freehand lasso polygons can't be vertex-edited after drawing (rectangles
  can be resized via their 8 handles or dragged to move in Pan mode).
- One PDF per project (open several instances for parallel catalogs).

## References

The table detection/extraction cascade (OpenCV morphological grid & shaded-band
detection, 1D vertical whitespace column projection, and multi-row header
flattening) and automated page object heuristics are inspired by:

- Nandurbarkar, S., Chaudhari, A. Y., & Mulla, R. (2026). *SPARTAN: automated
  table detection and extraction from documents using advanced OpenCV
  heuristics and OCR techniques*. **Scientific Reports** (Springer Nature).
  [https://doi.org/10.1038/s41598-026-44325-7](https://doi.org/10.1038/s41598-026-44325-7)
