"""Headless end-to-end smoke test.

Builds a synthetic one-page catalog PDF (title, description, product photo,
ruled spec table), annotates it programmatically the same way the UI would,
runs the processing pipeline, checks the export output, and finally boots
the main window offscreen to catch UI wiring errors.

Run from the repo root:  python tests/smoke_test.py
"""

import json
import os
import shutil
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catalog_digitizer.pdfcompat import fitz  # noqa: E402
from catalog_digitizer.models import Annotation, Product, Project  # noqa: E402
from catalog_digitizer.processing.pipeline import process_product  # noqa: E402
from catalog_digitizer.export import write_manifest  # noqa: E402
from catalog_digitizer import mapping  # noqa: E402

PASS = 0


def check(cond, message):
    global PASS
    if not cond:
        raise AssertionError(message)
    PASS += 1
    print(f"  ok: {message}")


def build_pdf(path):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4
    page.insert_text((50, 60), "EC254 GT (Friction Top)", fontsize=22)
    page.insert_textbox(
        fitz.Rect(50, 80, 420, 140),
        "Close surface friction-top modular belt for inclined conveying. "
        "FDA and EU approved materials, excellent cleanability.",
        fontsize=10,
    )
    # "Product photo": a filled shape with white margin around it
    page.draw_rect(fitz.Rect(70, 180, 240, 300), color=(0.1, 0.3, 0.8),
                   fill=(0.2, 0.45, 0.85))
    # Ruled table: 3 cols x 4 rows at (50, 350)
    x0, y0, cw, rh, ncols, nrows = 50, 350, 110, 26, 3, 4
    cells = [
        ["Property", "PP", "POM"],
        ["Pitch", "25.4 mm", "25.4 mm"],
        ["Belt Strength", "14000 N/m", "14000 N/m"],
        ["Belt Weight", "5.2 kg/m2", "5.2 kg/m2"],
    ]
    for r in range(nrows + 1):
        page.draw_line((x0, y0 + r * rh), (x0 + ncols * cw, y0 + r * rh))
    for c in range(ncols + 1):
        page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + nrows * rh))
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            page.insert_text((x0 + c * cw + 5, y0 + r * rh + 17), text, fontsize=9)
    # White text on a dark panel (like red table-header cells) - must be
    # auto-inverted before OCR
    page.draw_rect(fitz.Rect(350, 180, 545, 225), color=None,
                   fill=(0.12, 0.12, 0.3))
    page.insert_text((360, 208), "HEADER 42", fontsize=14, color=(1, 1, 1))
    # Borderless key:value spec list (no ruling lines at all)
    specs = [("Pitch:", "8 mm / 0.315 inch"), ("Flight:", "No"),
             ("Color:", "Blue"), ("Cleanability:", "Good")]
    for i, (key, value) in enumerate(specs):
        y = 500 + i * 22
        page.insert_text((50, y), key, fontsize=10)
        page.insert_text((170, y), value, fontsize=10)
    doc.save(path)
    doc.close()


def main():
    tmp = tempfile.mkdtemp(prefix="catdig_smoke_")
    try:
        pdf_path = os.path.join(tmp, "catalog.pdf")
        build_pdf(pdf_path)
        print("== pipeline ==")

        project = Project(pdf_path=pdf_path, supplier="Modutech")
        # The pipeline assertions below expect byte-exact text-layer values.
        project.settings["extraction_mode"] = "hybrid"
        product = project.add_product(Product())
        anns = [
            Annotation(product_id=product.id, page=0, kind="rect",
                       rect=[45, 35, 420, 70], role="title"),
            Annotation(product_id=product.id, page=0, kind="rect",
                       rect=[45, 78, 425, 142], role="description"),
            Annotation(product_id=product.id, page=0, kind="rect",
                       rect=[50, 160, 260, 320], role="product_image"),
            Annotation(product_id=product.id, page=0, kind="lasso",
                       rect=[60, 170, 250, 310],
                       polygon=[[70, 180], [240, 180], [240, 300], [70, 300]],
                       role="technical_drawing"),
            Annotation(product_id=product.id, page=0, kind="rect",
                       rect=[45, 344, 385, 460], role="spec_table"),
            # Second description block further down the page - the product
            # description must concatenate both, in reading order.
            Annotation(product_id=product.id, page=0, kind="rect",
                       rect=[45, 485, 330, 595], role="description"),
        ]
        project.annotations.extend(anns)

        out_root = os.path.join(tmp, "export")
        os.makedirs(out_root)
        pdir = process_product(project, product, out_root)

        check(product.title.startswith("EC254 GT"), f"title autofilled: {product.title!r}")
        check("modular belt" in product.description.lower(), "description autofilled")
        check("Cleanability" in product.description
              and product.description.index("belt")
              < product.description.index("Cleanability")
              and "\n\n" in product.description,
              "both description annotations concatenated in reading order")

        stale_proj = Project()
        stale_prod = stale_proj.add_product(Product(description="stale garbage"))
        stale_proj.annotations.append(Annotation(
            product_id=stale_prod.id, page=1, rect=[0, 10, 5, 20],
            role="description", result={"text": "Second"}))
        stale_proj.annotations.append(Annotation(
            product_id=stale_prod.id, page=0, rect=[0, 50, 5, 60],
            role="description", result={"text": "First"}))
        stale_proj.rebuild_description(stale_prod)
        check(stale_prod.description == "First\n\nSecond",
              "rebuild_description orders by page and replaces stale value")
        check(os.path.isfile(os.path.join(pdir, "images", "hero.png")), "images/hero.png written")
        check(os.path.isfile(os.path.join(pdir, "drawings", "drawing.png")), "drawings/drawing.png written")
        check(os.path.isfile(os.path.join(pdir, "tables", "technical.csv")), "tables/technical.csv written")
        check(os.path.isfile(os.path.join(pdir, "ocr", "title.txt")), "ocr/title.txt written")
        check(os.path.isfile(os.path.join(pdir, "metadata.json")), "metadata.json written")
        check(os.path.isfile(os.path.join(pdir, "tables", "technical.png")),
              "reference crop saved next to table CSV")
        check(os.path.isfile(os.path.join(pdir, "pages", "page_1.png"))
              and os.path.isfile(os.path.join(pdir, "pages", "pages.pdf")),
              "whole source page PNG + exact pages.pdf exported")
        check(os.path.isfile(os.path.join(pdir, "ocr", "title.png"))
              and os.path.isfile(os.path.join(pdir, "ocr", "description.png")),
              "reference crops saved next to OCR text")

        from PIL import Image
        img = Image.open(os.path.join(pdir, "images", "hero.png"))
        check(img.size == (1200, 1200), f"uniform square canvas: {img.size}")

        rows = anns[4].result.get("rows")
        check(rows and rows[0][0] == "Property" and len(rows) == 4,
              f"table extracted: {len(rows)}x{len(rows[0])}")

        feats = mapping.table_to_features(rows, skip_first_row=True)
        check({"name": "Pitch", "value": "25.4 mm"} in feats, "table -> features mapping")
        parts = mapping.table_to_parts(mapping.transpose(rows))
        check(len(parts) == 2 and parts[0]["attributes"]["Pitch"] == "25.4 mm",
              f"transposed table -> {len(parts)} parts (PP / POM variants)")
        product.parts = parts

        # Re-run to confirm idempotency and get parts into metadata
        process_product(project, product, out_root)
        with open(os.path.join(pdir, "metadata.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        check(meta["product"]["title"].startswith("EC254 GT"), "metadata product title")
        check(len(meta["parts"]) == 2 and meta["parts"][0]["source_key"].startswith("modutech:"),
              f"metadata parts with source_key: {meta['parts'][0]['source_key']}")
        check(meta["db_mapping"], "db_mapping notes embedded")
        page_assets = [a for a in meta["assets"] if a["kind"] == "catalog_page"]
        check(len(page_assets) == 1
              and page_assets[0]["file"] == "pages/page_1.png"
              and page_assets[0]["page"] == 1
              and meta["pages_pdf"] == "pages/pages.pdf",
              f"catalog page in assets[] for product detail page: {page_assets}")
        check(any(a["kind"] == "product_image" for a in meta["assets"]),
              "cropped product images still in assets[] alongside catalog pages")

        manifest_path = write_manifest(project, out_root)
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
        check(manifest["product_count"] == 1, "import_manifest.json written")

        # Project round-trip
        proj_path = os.path.join(tmp, "test.catproj.json")
        project.save(proj_path)
        loaded = Project.load(proj_path)
        check(len(loaded.annotations) == 6 and loaded.product(product.id).title == product.title,
              "project save/load round-trip")

        print("== ocr & unmapped-font recovery ==")
        from catalog_digitizer.processing import ocr, tables

        check(ocr.looks_garbled("(cid:53)(cid:22)(cid:84) 2750"), "cid noise detected")
        check(ocr.looks_garbled("塡塢塣塤"), "identity-cmap noise detected")
        check(not ocr.looks_garbled("kg/m² | lb/sqft² -40 / +200 °C"),
              "legit units text not flagged")

        shifted = "7YVK\\J[-LH[\\YLZHUK-\\UJ[PVUHS)LULÄ[Z"
        check(ocr.looks_garbled(shifted), "shifted-encoding heading detected")
        check(ocr.looks_garbled(
            shifted + "\n- Closed surface with inverted pyramid pattern."),
            "mixed block flagged via per-line check")
        check(not ocr.looks_garbled(
            "- Optimal design of sprocket teeth, and belt underside provides\n"
            "- Headless pin making it very easy to install and remove the belt."),
            "clean bullet lines not flagged")
        check(not ocr.looks_garbled("Belt Strength"), "short spec label not flagged")
        check(ocr.looks_garbled(")V_;YHUZMLY"),
              "short shifted fragment (Box Transfer) detected")
        print(f"  ocr backend: {ocr.backend_info()}")

        doc = fitz.open(pdf_path)
        res_desc = ocr.extract_text(doc, 0, [45, 78, 425, 142])
        doc.close()
        check(res_desc["engine"] == "pdf-text"
              and "modular belt" in res_desc["text"].lower(),
              "clean region keeps exact text layer (no OCR detour)")

        doc = fitz.open(pdf_path)
        res = ocr.raster_ocr(doc, 0, [45, 35, 420, 70], engine="rapidocr", dpi=300)
        res_inv = ocr.raster_ocr(doc, 0, [350, 180, 545, 225],
                                 engine="rapidocr", dpi=300)
        doc.close()
        check(res and "EC254" in res["text"].replace(" ", ""),
              f"RapidOCR reads rendered text: {res['text']!r}")
        check(res_inv and "42" in res_inv["text"],
              f"white-on-dark panel auto-inverted and read: {res_inv['text']!r}")

        # Detector boxes must be reassembled into printed lines in reading
        # order: a wide heading split into two overlapping boxes has to come
        # back as ONE line, not two out-of-order ones.
        grouped = ocr._line_group([
            (1649, 94, 2045, 167, "Benefits"),            # returned 2nd/1st
            (74, 88, 1694, 175, "Product Features and"),
            (75, 225, 766, 282, "- Easy to clean"),
        ])
        check(len(grouped) == 2, f"boxes grouped into 2 printed lines: {len(grouped)}")
        check([b[4] for b in grouped[0][4]] == ["Product Features and", "Benefits"],
              "same-line boxes merged left-to-right in reading order")
        check(grouped[1][4][0][4] == "- Easy to clean",
              "separate printed line kept separate, ordered top-to-bottom")

        rows2, info2 = tables.extract_table(pdf_path, 0, [45, 344, 385, 460])
        check(rows2 == rows and info2["garbled_cells"] == 0,
              "clean table: no cells flagged, rows unchanged")

        # Simulate a subsetted font without ToUnicode: treat the "Pitch" cell
        # as garbled and verify the recovery machinery blanks it (both the
        # MuPDF second opinion and the OCR result get vetoed by the patch,
        # which proves each stage actually ran on the real cell raster).
        # Exact match, so the page-wide font samples stay healthy.
        real_garbled = ocr.looks_garbled
        ocr.looks_garbled = lambda t: t.strip() == "Pitch" or real_garbled(t)
        try:
            rows3, info3 = tables.extract_table(pdf_path, 0, [45, 344, 385, 460])
        finally:
            ocr.looks_garbled = real_garbled
        check(info3["garbled_cells"] == 1 and info3["unreadable_cells"] == 1,
              f"garbled cell routed through recovery: {info3}")
        check(rows3[1][0] == "" and rows3[1][1] == "25.4 mm",
              "unreadable cell blanked, neighbors intact")

        # Font forensics: declare every font broken and verify the whole
        # table is re-read from pixels through real OCR - this is the path
        # that fixes scrambled/dropped cells the text heuristics can't see.
        real_font_broken = tables._font_broken
        tables._font_broken = lambda sample: True
        try:
            rows4, info4 = tables.extract_table(pdf_path, 0, [45, 344, 385, 460])
        finally:
            tables._font_broken = real_font_broken
        check(info4["suspect_cells"] == 12 and "rapidocr" in info4["engines"],
              f"broken-font cells re-read via OCR: {info4['suspect_cells']} cells, "
              f"engines {info4['engines']}")
        check("Pitch" in rows4[1][0] and any("25.4" in c for c in rows4[1]),
              f"OCR round-trip preserved cell content: {rows4[1]}")

        # Pure-OCR mode on a ruled table: vector grid + one OCR pass
        rows5, info5 = tables.extract_table(pdf_path, 0, [45, 344, 385, 460],
                                            mode="ocr")
        check(info5["mode"] == "ocr" and info5["engines"] == ["rapidocr"],
              f"pure-OCR mode engaged: {info5['engines']}")
        check(rows5 and rows5[0][0] == "Property"
              and any("25.4" in c for c in rows5[1]),
              f"pure-OCR ruled table content: {rows5[1] if rows5 else None}")

        # Pure-OCR mode on a borderless key:value list: the grid is
        # reconstructed by SPARTAN vertical whitespace projection - no
        # text-layer geometry, so double text layers can't create phantom rows.
        rows6, info6 = tables.extract_table(pdf_path, 0, [45, 485, 330, 595],
                                            mode="ocr")
        check(rows6 is not None and len(rows6) == 4
              and all(len(r) == 2 for r in rows6),
              f"borderless list clustered into "
              f"{len(rows6) if rows6 else 0}x2 grid: {rows6}")
        check(rows6[1][0].startswith("Flight") and "No" in rows6[1][1],
              f"spec list row intact: {rows6[1]}")

        print("== SPARTAN page auto-detection ==")
        from catalog_digitizer.processing import layout
        auto_regs = layout.detect_page_objects(pdf_path, 0)
        auto_roles = [r.role for r in auto_regs]
        check("title" in auto_roles and "description" in auto_roles,
              f"auto-detect found title + description: {auto_roles}")
        check(sum(1 for r in auto_roles if r in ("spec_table", "dimension_table")) >= 2,
              f"auto-detect found ruled + borderless tables: {auto_roles}")
        check(any(r in ("product_image", "technical_drawing") for r in auto_roles),
              f"auto-detect found visual object: {auto_roles}")

        print("== ui (offscreen) ==")
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv)
        from catalog_digitizer.ui.main_window import MainWindow
        win = MainWindow()
        win._load_pdf(pdf_path, loaded, proj_path)
        app.processEvents()
        check(win.doc is not None and win.doc.page_count == 1, "main window loaded PDF")
        check(win.queue.tree.topLevelItemCount() == 1, "review queue shows the product")
        win.current_pid = product.id
        win._reload_panel()
        app.processEvents()
        check(win.panel.f_title.text().startswith("EC254 GT"), "product panel populated")
        check(len(win.view._scene.items()) > 5, "annotations rendered on page")
        # Simulate drawing programmatically
        win.role_combo.setCurrentIndex(0)
        win._on_annotation_drawn("rect", 0, [300, 200, 400, 300], [])
        check(len(loaded.annotations_for_product(product.id)) == 7, "annotation via UI path")
        # Deep zoom must re-render the page raster, not scale pixels
        from catalog_digitizer.ui.pdf_view import RENDER_SCALE
        win.view._zoom = 3.0
        win.view._maybe_rerender()
        check(win.view._pix_scale == 6.0
              and abs(win.view._pixmap_item.scale() - RENDER_SCALE / 6.0) < 1e-9,
              f"page re-rendered at {win.view._pix_scale:.0f}x for sharp zoom")
        win._dirty = False
        win.close()
        app.processEvents()

        print("== deterministic spacing repair (textfix) ==")
        from catalog_digitizer.processing import textfix
        check(textfix.available(), "wordninja segmenter available")
        glued = ("- Standardbelt increments 25,4mm.\n"
                 "- Pleasecontactwithcustomerserviceforprecisebeltmeasurements.\n"
                 "- beltpull capacity for widerbelts.\n"
                 "Cleanability Proofer Modutech FDA POM MP80C measurements")
        fixed_txt, ch = textfix.repair_spacing(glued)
        check(ch and "Standard belt" in fixed_txt and "25,4 mm" in fixed_txt,
              "glued words and digit+unit split")
        check("Please contact with customer service for precise belt measurements."
              in fixed_txt, "long run-on sentence segmented")
        check("belt pull" in fixed_txt and "wider belts" in fixed_txt,
              "short glued pairs split")
        check(all(w in fixed_txt for w in
                  ("Cleanability", "Proofer", "Modutech", "FDA", "POM", "MP80C",
                   "measurements")),
              "brand terms, acronyms, codes and real words left intact")
        check(textfix._skeleton(fixed_txt) == textfix._skeleton(glued),
              "spacing repair is whitespace-only (data safe)")
        # Regression: real words / domain terms that a naive segmenter splits
        # into junk ("Acetal" -> "Ace tal"). Frequency data must protect them.
        never_split = ["Acetal", "Infeed", "Outfeed", "airflow", "Stackers",
                       "Calendering", "Takeaway", "Prewashing", "Debonning",
                       "avaliable", "Sciver", "Depalletizing", "Sprockets"]
        wrong = [w for w in never_split if textfix.split_run(w)]
        check(not wrong, f"real words never split apart (offenders: {wrong})")
        again, ch2 = textfix.repair_spacing(fixed_txt)
        check(not ch2 and again == fixed_txt, "repair is idempotent")
        custom, _ = textfix.repair_spacing("Flushgridsurface", {"flushgridsurface"})
        check(custom == "Flushgridsurface", "protected_words honored")

        print("== batch script on an exported folder ==")
        import subprocess
        script_dir = os.path.join(tmp, "fixme")
        os.makedirs(os.path.join(script_dir, "mp80_c", "ocr"))
        meta_in = {"product": {"title": "MP 80 C",
                               "description": "- Standardbelt increments 25,4mm.",
                               "notes": None},
                   "feature_bullets": ["Headless pin for widerbelts."],
                   "features": [{"name": "Belt Strength", "value": "2750 - 188"}],
                   "texts": [{"text": "Pleasecontactwithcustomerservice."}]}
        with open(os.path.join(script_dir, "mp80_c", "metadata.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(meta_in, fh)
        with open(os.path.join(script_dir, "mp80_c", "ocr", "description.txt"), "w",
                  encoding="utf-8") as fh:
            fh.write("- Standardbelt increments 25,4mm.\n")
        with open(os.path.join(script_dir, "import_manifest.json"), "w",
                  encoding="utf-8") as fh:
            json.dump({"products": [{"slug": "mp80_c", "metadata": meta_in}]}, fh)

        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(
            [sys.executable, os.path.join(repo, "tools", "fix_export_spacing.py"),
             script_dir], capture_output=True, text=True)
        check(proc.returncode == 0, f"fix_export_spacing.py ran (rc={proc.returncode})")
        with open(os.path.join(script_dir, "mp80_c", "metadata.json"),
                  encoding="utf-8") as fh:
            meta_out = json.load(fh)
        check(meta_out["product"]["description"] == "- Standard belt increments 25,4 mm.",
              f"script fixed metadata description: {meta_out['product']['description']!r}")
        check(meta_out["feature_bullets"][0] == "Headless pin for wider belts.",
              "script fixed feature_bullets")
        check(meta_out["texts"][0]["text"] == "Please contact with customer service.",
              "script fixed texts[]")
        check(meta_out["features"][0]["value"] == "2750 - 188",
              "script left feature values alone without --all")
        with open(os.path.join(script_dir, "import_manifest.json"),
                  encoding="utf-8") as fh:
            man_out = json.load(fh)
        check("Standard belt" in man_out["products"][0]["metadata"]["product"]["description"],
              "script fixed import_manifest.json too")
        with open(os.path.join(script_dir, "mp80_c", "ocr", "description.txt"),
                  encoding="utf-8") as fh:
            check("Standard belt increments 25,4 mm." in fh.read(),
                  "script fixed ocr/*.txt")
        check(os.path.isfile(os.path.join(script_dir, "mp80_c", "metadata.json.bak")),
              "script left .bak backups")

        print("== llm proofread/translate (fake client) ==")
        from catalog_digitizer.processing import llm
        from catalog_digitizer.export import build_metadata
        import re as _re

        class FakeClient(llm.OllamaClient):
            """No server. Proofread = add a space after commas (skeleton-
            preserving). Translate = '[<locale>] ' + text."""
            def status(self):
                return "ready"
            def generate(self, prompt, system="", **kw):
                if "translator" in system:
                    loc = "id" if "Indonesian" in system else "xx"
                    body = prompt.split("\n\n", 1)[-1] if "\n\n" in prompt else prompt
                    return f"[{loc}] {body.strip()}"
                return _re.sub(r",(\S)", r", \1", prompt.split("\n\n", 1)[-1])

        fake = FakeClient()
        # 1. Guard: spacing-only edit accepted; any char change rejected.
        out, changed = fake.proofread("Close,Friction,Surface")
        check(out == "Close, Friction, Surface" and changed,
              f"proofread applies spacing-only fix: {out!r}")

        class TamperClient(llm.OllamaClient):
            def generate(self, prompt, system="", **kw):
                return "2750 - 999  totally rewritten text"
        tampered, ch2 = TamperClient().proofread("2750 - 188")
        check(tampered == "2750 - 188" and not ch2,
              "proofread guard rejects any non-whitespace change (data safe)")
        check(llm._skeleton("a b\nc") == llm._skeleton("ab  c"),
              "skeleton ignores whitespace and case")

        # Per-line reconciliation: the model fixes spacing on every line but
        # adds a stray colon on ONE line. The good lines must survive; only
        # the tampered line falls back to the original.
        class MixedClient(llm.OllamaClient):
            def generate(self, prompt, system="", **kw):
                return ("Important Notes\n"
                        "Standard belt increments: 50,8 mm.\n"   # added colon
                        "Please contact customer service.")
        block = ("ImportantNotes\n"
                 "Standardbeltincrements50,8mm.\n"
                 "Pleasecontactcustomerservice.")
        fixed, fch = MixedClient().proofread(block)
        lines = fixed.split("\n")
        check(fch and lines[0] == "Important Notes"
              and lines[2] == "Please contact customer service.",
              f"per-line proofread keeps the good lines: {lines}")
        check(lines[1] == "Standardbeltincrements50,8mm.",
              "the one tampered line (added colon) falls back to original")
        check(llm._skeleton(fixed) == llm._skeleton(block),
              "reconciled result still character-identical to input (data safe)")

        # Tidy pass is whitespace-only and safe.
        tclient = llm.OllamaClient()
        check(llm._tidy("50,8 mm .  Non-standard  belt") == "50,8 mm. Non-standard belt",
              "tidy drops space-before-punct and collapses runs")

        # 2. Pipeline enrichment end-to-end with the fake client.
        proj2 = Project(pdf_path=pdf_path, supplier="Modutech")
        proj2.settings.update({"llm_enabled": True, "llm_proofread": "prose",
                               "llm_translate_locales": ["id"]})
        prod2 = proj2.add_product(Product())
        proj2.annotations.append(Annotation(
            product_id=prod2.id, page=0, rect=[45, 78, 425, 142],
            role="description"))
        proj2.annotations.append(Annotation(
            product_id=prod2.id, page=0, rect=[45, 344, 385, 460],
            role="spec_table"))
        prod2.features = [{"name": "Belt Strength", "value": "2750 - 188"}]
        out2 = os.path.join(tmp, "export_llm")
        os.makedirs(out2)
        process_product(proj2, prod2, out2, llm_client=fake)
        check(prod2.translations.get("id", {}).get("description", "").startswith("[id]"),
              f"description translated -> id: "
              f"{prod2.translations.get('id', {}).get('description', '')[:40]!r}")
        check(prod2.features[0]["value"] == "2750 - 188",
              "feature value untouched under prose-scope proofread + translate")

        meta2 = build_metadata(proj2, prod2, proj2.annotations_for_product(prod2.id))
        tr_rows = meta2["translations"]
        check(any(r["locale"] == "id" and r["field"] == "description"
                  for r in tr_rows),
              f"metadata carries catalog_translations rows: {tr_rows}")
        check(all(r["locale"] != "en" for r in tr_rows),
              "English not emitted as a translation (base-table fallback)")

        # 3. scope='all' proofreads feature values but stays data-safe.
        proj3 = Project(pdf_path=pdf_path, supplier="M")
        proj3.settings.update({"llm_enabled": True, "llm_proofread": "all",
                               "llm_translate_locales": []})
        prod3 = proj3.add_product(Product(title="X"))
        proj3.annotations.append(Annotation(product_id=prod3.id, page=0,
                                            rect=[45, 78, 425, 142], role="description"))
        prod3.features = [{"name": "Surface", "value": "Close,Smooth"},
                          {"name": "Strength", "value": "2750 - 188"}]
        out3 = os.path.join(tmp, "export_llm3")
        os.makedirs(out3)
        process_product(proj3, prod3, out3, llm_client=fake)
        vals = {f["name"]: f["value"] for f in prod3.features}
        check(vals["Surface"] == "Close, Smooth" and vals["Strength"] == "2750 - 188",
              f"scope=all fixes spacing in feature values, digits safe: {vals}")

        # 4. Live check - only if the real model is pulled and reachable.
        #    Uses probe() so a broken GPU runner auto-falls back to CPU.
        live = llm.OllamaClient(model=llm.DEFAULT_MODEL)
        if live.status() == "ready":
            probe = live.probe()
            check(probe in ("ok", "ok-cpu"),
                  f"LIVE model responds (backend: {live.backend}): {probe}")
            res, _c = live.proofread("MicroPitchModular Belt Series")
            tr = live.translate("Closed surface with inverted pyramid pattern.", "id")
            check(llm._skeleton(res) == llm._skeleton("MicroPitchModular Belt Series"),
                  f"LIVE proofread preserves content (skeleton guard): {res!r}")
            check(tr and len(tr) > 5 and llm._skeleton(tr) != llm._skeleton(
                  "Closed surface with inverted pyramid pattern."),
                  f"LIVE translate -> id returned different text: {tr!r}")
        else:
            print(f"  skip: live LLM check ({live.status()}; "
                  f"pull {llm.DEFAULT_MODEL} to enable)")

        print(f"\nALL {PASS} CHECKS PASSED")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
