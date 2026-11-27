"""Tests for SPARTAN-inspired table extraction and automated page object
detection.

Runs cleanly with either the full requirements stack (PyMuPDF + OpenCV +
pdfplumber + PySide6 + RapidOCR) or a minimal numpy + PySide6 environment
(automatically running all pure-logic & UI dialog tests and exercising the
full PDF/OpenCV end-to-end tests whenever fitz & cv2 are installed).

Run from repo root:  python tests/test_spartan.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import types

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_HAS_FULL_STACK = True
try:
    import cv2  # noqa: F401
    import pdfplumber  # noqa: F401
    from catalog_digitizer.pdfcompat import fitz  # noqa: F401
except Exception:
    _HAS_FULL_STACK = False
    # Allow pure-geometry, mapping and PySide6 UI tests to import production
    # modules cleanly even in a minimal interpreter without PyMuPDF/OpenCV.
    if "fitz" not in sys.modules and "pymupdf" not in sys.modules:
        sys.modules["fitz"] = types.ModuleType("fitz")
    if "cv2" not in sys.modules:
        sys.modules["cv2"] = types.ModuleType("cv2")

PASS = 0


def check(cond, message):
    global PASS
    if not cond:
        raise AssertionError(message)
    PASS += 1
    print(f"  ok: {message}")


def test_whitespace_projection():
    print("== SPARTAN vertical whitespace projection ==")
    # Import directly from tables.py (fitz is lazy-broken only if missing, so
    # fall back cleanly if fitz isn't installed in this Python).
    from catalog_digitizer.processing import tables

    # Right-aligned numeric columns: every row has a DIFFERENT left edge x0,
    # which broke the old greedy left-edge clustering heuristic.
    boxes = [
        # Row 0 (header)
        (50, 10, 110, 22, "Material"),
        (165, 10, 210, 22, "Pitch"),
        (250, 10, 310, 22, "Strength"),
        # Row 1 (short vs long numbers, right-aligned to x=210 and x=310)
        (50, 30, 70, 42, "PP"),
        (195, 30, 210, 42, "8"),
        (275, 30, 310, 42, "14000"),
        # Row 2
        (50, 50, 82, 62, "POM"),
        (178, 50, 210, 62, "25.4"),
        (285, 50, 310, 62, "950"),
        # Row 3
        (50, 70, 72, 82, "PE"),
        (172, 70, 210, 82, "50.8"),
        (268, 70, 310, 82, "22500"),
    ]
    grid = tables._cluster_boxes(boxes)
    check(len(grid) == 4 and all(len(r) == 3 for r in grid),
          f"right-aligned numeric table -> 4x3 grid: {grid}")
    check(grid[1] == ["PP", "8", "14000"] and grid[2] == ["POM", "25.4", "950"],
          f"right-aligned cells stayed in exact columns: {grid[1]}, {grid[2]}")

    # Full-width banner row must NOT bridge real vertical whitespace gutters.
    with_banner = [(50, 0, 305, 10, "Technical Information - Standard Series")] + [
        (x0, y0 + 20, x1, y1 + 20, t) for x0, y0, x1, y1, t in boxes
    ]
    grid_b = tables._cluster_boxes(with_banner)
    check(len(grid_b) == 5 and len(grid_b[0]) == 3,
          f"banner row preserved 3 data columns: {len(grid_b)}x{len(grid_b[0])}")
    check(grid_b[2] == ["PP", "8", "14000"],
          f"data rows unaffected by banner: {grid_b[2]}")

    # Explicit visual row_bands (horizontal-only / shaded-row table) + whitespace cols.
    bands = [(5, 25), (25, 45), (45, 65), (65, 88)]
    grid_rb = tables._cluster_boxes(boxes, row_bands=bands)
    check(grid_rb == grid, "explicit row_bands + whitespace projection matches grid")

    # Single-column Key: Value fallback preserved.
    kv_boxes = [
        (50, 10, 200, 22, "Pitch: 25.4 mm"),
        (50, 30, 180, 42, "Flight: No"),
        (50, 50, 175, 62, "Color: Blue"),
    ]
    kv_grid = tables._cluster_boxes(kv_boxes)
    check(kv_grid == [["Pitch:", "25.4 mm"], ["Flight:", "No"], ["Color:", "Blue"]],
          f"colon-split spec list preserved: {kv_grid}")

    # Wrapped multi-line rows in 2-col borderless spec lists:
    # 1) top-wrapped key with bottom-aligned value ("Min. Nosebar" / "Diameter:")
    # 2) top-aligned value with wrapped key ("Belt" / "Surface:")
    # 3) wrapped value continuation ("Close, Negative" / "Pyramid Surface")
    wrap_boxes = [
        (30, 100, 75, 110, "Pitch:"), (150, 100, 240, 110, "8 mm / 0.315 inch"),
        (30, 120, 60, 130, "Belt"), (150, 120, 235, 130, "Close, Negative"),
        (30, 132, 78, 142, "Surface:"),
        (150, 144, 240, 154, "Pyramid Surface"),
        (30, 170, 95, 180, "Cleanability:"), (150, 170, 185, 180, "Good"),
        (30, 190, 102, 200, "Min. Nosebar"),
        (30, 202, 82, 212, "Diameter:"), (150, 202, 245, 212, "6 mm / 0.236 inch"),
    ]
    wrap_grid = tables._cluster_boxes(wrap_boxes)
    check(wrap_grid == [
        ["Pitch:", "8 mm / 0.315 inch"],
        ["Belt Surface:", "Close, Negative Pyramid Surface"],
        ["Cleanability:", "Good"],
        ["Min. Nosebar Diameter:", "6 mm / 0.236 inch"],
    ], f"wrapped multiline borderless rows merged cleanly: {wrap_grid}")

    # Merged colspan / rowspan handling in _cell_bbox: spanned None slots
    # must return None rather than slicing a merged parent cell in half.
    colspan_bb = [
        [(0, 0, 100, 30), None, (100, 0, 200, 30), None],
        [(0, 30, 50, 50), (50, 30, 100, 50), (100, 30, 150, 50), (150, 30, 200, 50)],
    ]
    check(tables._cell_bbox(colspan_bb, 0, 1) is None
          and tables._cell_bbox(colspan_bb, 0, 3) is None,
          "colspan None slots return None (never sliced in half)")
    rowspan_bb = [
        [(0, 0, 50, 60), (50, 0, 100, 30)],
        [None, (50, 30, 100, 60)],
    ]
    check(tables._cell_bbox(rowspan_bb, 1, 0) is None,
          "rowspan None slot returns None")
    unmerged_empty_bb = [
        [(0, 0, 50, 30), (50, 0, 100, 30)],
        [(0, 30, 50, 50), None],
    ]
    check(tables._cell_bbox(unmerged_empty_bb, 1, 1) == (50, 30, 100, 50),
          "unmerged empty cell bbox still reconstructed cleanly")

    # Stacked multi-line cells inside a ruled grid keep explicit newlines.
    ruled_bb = [[(0, 0, 80, 40), (80, 0, 180, 40)]]
    stacked_boxes = [
        (10, 4, 30, 16, "°C"),
        (10, 22, 30, 34, "°F"),
        (90, 4, 160, 16, "-40 / +93"),
        (90, 22, 165, 34, "-40 / +200"),
    ]
    stacked_grid = tables._boxes_into_cells(stacked_boxes, ruled_bb, (0.0, 0.0))
    check(stacked_grid == [["°C\n°F", "-40 / +93\n-40 / +200"]],
          f"stacked multi-line cells preserve newlines: {stacked_grid}")

    # Polarity detection & contrast stretching on white-on-medium-grey cells,
    # empty solid-fill rejection, and CJK/fullwidth OCR symbol normalization.
    from catalog_digitizer.processing import ocr
    grey_cell = np.full((60, 140, 3), 142, dtype=np.uint8)
    grey_cell[18:42, 30:110] = 255
    check(ocr.has_visible_glyphs(grey_cell) and ocr.is_light_on_dark(grey_cell),
          "white-on-medium-grey cell detected as light-on-dark with glyphs")
    prepped = ocr._prep_for_ocr(grey_cell)
    inner = prepped[ocr._OCR_MARGIN:-ocr._OCR_MARGIN, ocr._OCR_MARGIN:-ocr._OCR_MARGIN]
    check(float(np.median(inner)) >= 245.0 and int(inner.min()) <= 10,
          "white-on-medium-grey cell inverted & stretched to crisp black-on-white")

    empty_red = np.zeros((40, 100, 3), dtype=np.uint8)
    empty_red[:, :] = [175, 25, 32]
    check(not ocr.has_visible_glyphs(empty_red),
          "empty solid dark-red cell rejected (prevents stray '_')")

    check(ocr.normalize_ocr_symbols("℃ ｜ ℉ 。C 0。F") == "°C | °F °C 0°F",
          "CJK/fullwidth OCR lookalikes normalized cleanly")


def test_header_flattening():
    print("== SPARTAN multi-row header flattening ==")
    from catalog_digitizer import mapping

    grouped = [
        ["", "Strength", "", "Temperature", ""],
        ["Material", "N/mm", "lb/ft", "°C", "°F"],
        ["PP", "14000", "960", "+1..+100", "+34..+212"],
        ["POM", "24000", "1645", "-40..+90", "-40..+194"],
    ]
    check(mapping.detect_header_rows(grouped) == 2,
          "grouped 2-row header detected")
    flat = mapping.flatten_headers(grouped)
    check(flat[0] == ["Material", "Strength (N/mm)", "Strength (lb/ft)",
                      "Temperature (°C)", "Temperature (°F)"],
          f"parent/child headers flattened cleanly: {flat[0]}")
    parts = mapping.table_to_parts(flat)
    check(len(parts) == 2 and parts[0]["attributes"]["Strength (N/mm)"] == "14000",
          f"flattened table maps directly to parts: {parts[0]}")

    normal = [
        ["Material", "Pitch", "Weight"],
        ["PP", "25.4 mm", "5.2 kg/m2"],
        ["POM", "25.4 mm", "7.4 kg/m2"],
    ]
    check(mapping.detect_header_rows(normal) == 1,
          "standard 1-row header not falsely flagged")
    check(mapping.flatten_headers(normal) == normal,
          "standard 1-row table left untouched")

    kv = [
        ["Pitch", "25.4 mm"],
        ["Surface", "Close"],
        ["Color", "Blue"],
    ]
    check(mapping.detect_header_rows(kv) == 1,
          "2-column key/value table not falsely flagged")

    # Multi-line headers collapse newlines into clean single-line attribute
    # names while stacked multi-line data values preserve their newlines.
    ml_grouped = [
        ["Diameter of idling\nrollers (min.)", "", "Temperature", ""],
        ["mm", "inch", "°C / °F", ""],
        ["6", "0.24", "-40 / +93\n-40 / +200", ""],
    ]
    ml_flat = mapping.flatten_headers(ml_grouped)
    check(ml_flat[0][0] == "Diameter of idling rollers (min.) (mm)"
          and ml_flat[0][1] == "Diameter of idling rollers (min.) (inch)",
          f"multiline merged headers flattened cleanly: {ml_flat[0][:2]}")
    check(ml_flat[1][2] == "-40 / +93\n-40 / +200",
          f"stacked cell value newlines preserved after normalize: {ml_flat[1][2]!r}")


def test_layout_heuristics():
    print("== SPARTAN layout heuristics (pure geometry + visual) ==")
    from catalog_digitizer.processing import layout

    # Outer-frame rejection (>=75% of page).
    check(layout.is_outer_frame([10, 10, 585, 830], 595, 842),
          "outer page frame (>=75%) rejected")
    check(not layout.is_outer_frame([50, 350, 380, 460], 595, 842),
          "normal table rect accepted")

    # Borderless table detection via whitespace spans.
    spans = [
        # Page header chrome (should be ignored)
        (280, 10, 315, 20, "Page 12"),
        # Borderless 2-col spec list
        (50, 500, 90, 512, "Pitch:"), (170, 500, 260, 512, "8 mm / 0.315 inch"),
        (50, 522, 92, 534, "Flight:"), (170, 522, 190, 534, "No"),
        (50, 544, 88, 556, "Color:"), (170, 544, 200, 556, "Blue"),
        (50, 566, 120, 578, "Cleanability:"), (170, 566, 205, 578, "Good"),
    ]
    found = layout.detect_whitespace_tables(spans, blocked_rects=[], page_w=595, page_h=842)
    check(len(found) == 1 and found[0].role == "spec_table",
          f"borderless spec table detected: {found}")

    # Borderless table must NOT swallow a large title directly above it.
    spans_with_title = [(50, 468, 155, 492, "MP80 NP")] + spans
    found_t = layout.detect_whitespace_tables(
        spans_with_title, blocked_rects=[], page_w=595, page_h=842)
    check(len(found_t) == 1 and found_t[0].rect[1] >= 492.0,
          f"large heading NOT swallowed by borderless spec table: {found_t}")

    # Overlapping / abutting partial table halves fuse into ONE table.
    halves = [
        layout.DetectedRegion([40, 300, 220, 400], "spec_table", 0.88, "opencv-grid", "left"),
        layout.DetectedRegion([180, 300, 420, 400], "dimension_table", 0.95, "vector-table", "right"),
    ]
    fused = layout.merge_table_regions(halves, 595, 842)
    check(len(fused) == 1 and fused[0].rect == [40, 300, 420, 400]
          and fused[0].role == "dimension_table",
          f"overlapping table halves merged into one unified box: {fused}")

    # Vertically stacked separate tables must NOT merge even if close.
    stacked = [
        layout.DetectedRegion([40, 300, 340, 410], "dimension_table", 0.95, "vector-table", "t1"),
        layout.DetectedRegion([40, 422, 550, 500], "dimension_table", 0.95, "vector-table", "t2"),
    ]
    unfused = layout.merge_table_regions(stacked, 595, 842)
    check(len(unfused) == 2, f"vertically stacked tables stay separate: {len(unfused)}")

    # Repeated-chrome text normalizer matches page numbers but separates titles.
    check(layout._normalize_chrome_text("www.modutech.com.tr 23")
          == layout._normalize_chrome_text("www.modutech.com.tr 24"),
          "chrome normalizer matches footer with changing page number")
    check(layout._normalize_chrome_text("MP80 NP")
          != layout._normalize_chrome_text("SM127 FG"),
          "chrome normalizer keeps distinct product titles separate")

    # Adjacent CAD drawing views fuse into one Technical Drawing, leaving photos alone.
    cad_parts = [
        layout.DetectedRegion([60, 165, 220, 285], "product_image", 0.90, "embedded-image", "photo"),
        layout.DetectedRegion([80, 610, 240, 650], "technical_drawing", 0.82, "vector-drawing", "left"),
        layout.DetectedRegion([255, 612, 315, 648], "technical_drawing", 0.82, "vector-drawing", "mid"),
        layout.DetectedRegion([335, 595, 395, 660], "technical_drawing", 0.82, "vector-drawing", "detail"),
    ]
    merged_vis = layout._merge_adjacent_drawings(cad_parts, 595, 842)
    draw_boxes = [r for r in merged_vis if r.role == "technical_drawing"]
    photo_boxes = [r for r in merged_vis if r.role == "product_image"]
    check(len(draw_boxes) == 1 and draw_boxes[0].rect == [80, 595, 395, 660]
          and len(photo_boxes) == 1,
          f"3 adjacent CAD views unified into 1 Technical Drawing: {draw_boxes}")

    # Footer URL + page number rejected as margin chrome.
    check(layout._is_margin_chrome([440, 795, 560, 818], 595, 842,
                                   text="23\nwww.modutech.com.tr"),
          "footer URL + page number rejected as margin chrome")

    # Blocked rects prevent double detection.
    blocked = layout.detect_whitespace_tables(
        spans, blocked_rects=[[45, 495, 270, 585]], page_w=595, page_h=842)
    check(len(blocked) == 0, "blocked region not double-detected as borderless table")

    # Visual role classification: line-art drawing vs colorful product photo.
    drawing = np.full((120, 160, 3), 255, dtype=np.uint8)
    drawing[20:100, 20:22] = 30
    drawing[20:100, 138:140] = 30
    drawing[20:22, 20:140] = 30
    drawing[98:100, 20:140] = 30
    check(layout.classify_visual_role(drawing, is_vector_cluster=False) == "technical_drawing",
          "monochrome white-background line art classified as technical_drawing")

    photo = np.zeros((120, 160, 3), dtype=np.uint8)
    photo[:, :, 0] = 40
    photo[:, :, 1] = 120
    photo[:, :, 2] = 210
    photo[30:90, 40:120, 0] = 190
    check(layout.classify_visual_role(photo, is_vector_cluster=False) == "product_image",
          "colored product render classified as product_image")

    # Diagonal blue product photo on mostly-white background must still be
    # product_image even when detected via OpenCV raster path.
    diag_photo = np.full((120, 160, 3), 255, dtype=np.uint8)
    diag_photo[35:85, 35:125] = [45, 95, 185]
    check(layout.classify_visual_role(diag_photo, is_vector_cluster=True) == "product_image",
          "colored product on mostly-white background classified as product_image")

    # RapidOCR v1 (tuple) and v2/v3 (RapidOCROutput) output normalization.
    from catalog_digitizer.processing import ocr
    quad = [[10, 20], [110, 20], [110, 35], [10, 35]]
    v1_out = ([(quad, "Pitch", 0.99)], [0.01])
    check(ocr._parse_rapid_boxes(v1_out) == [(10.0, 20.0, 110.0, 35.0, "Pitch")],
          "RapidOCR v1 tuple output parsed")
    v2_out = types.SimpleNamespace(boxes=[quad], txts=["Pitch"], scores=[0.99])
    check(ocr._parse_rapid_boxes(v2_out) == [(10.0, 20.0, 110.0, 35.0, "Pitch")],
          "RapidOCR v2/v3 RapidOCROutput parsed")
    check(ocr._parse_rapid_rec(([("Standard belt", 0.98)], [0.01])) == "Standard belt",
          "RapidOCR v1 rec-only output parsed")
    check(ocr._parse_rapid_rec(types.SimpleNamespace(txts=("Standard belt",))) == "Standard belt",
          "RapidOCR v2/v3 TextRecOutput parsed")


def test_dialogs_offscreen():
    print("== UI dialogs & MainWindow (offscreen PySide6) ==")
    from PySide6.QtWidgets import QApplication
    from catalog_digitizer.processing.layout import DetectedRegion
    from catalog_digitizer.ui.dialogs import AutoDetectDialog, TableImportDialog
    from catalog_digitizer.ui.main_window import MainWindow
    from catalog_digitizer.ui.pdf_view import PdfView, PreviewItem

    global _QT_APP
    _QT_APP = QApplication.instance() or QApplication(sys.argv)

    # TableImportDialog auto-enables multi-row header merge on grouped tables.
    grouped = [
        ["", "Strength", ""],
        ["Material", "N/mm", "lb/ft"],
        ["PP", "14000", "960"],
    ]
    tdlg = TableImportDialog(grouped, "parts")
    check(tdlg.f_flatten_hdr.isChecked(),
          "TableImportDialog auto-checked 'Merge multi-row header'")
    cur = tdlg._current_rows()
    check(cur[0] == ["Material", "Strength (N/mm)", "Strength (lb/ft)"],
          f"TableImportDialog preview flattened header: {cur[0]}")
    tdlg.close()

    # AutoDetectDialog role adjustment & quick filter buttons.
    regs = [
        DetectedRegion([50, 350, 380, 460], "dimension_table", 0.95, "vector-table", "4x3 ruled table"),
        DetectedRegion([70, 180, 240, 300], "product_image", 0.9, "embedded-image", "170x120 pt photo"),
        DetectedRegion([50, 40, 380, 70], "title", 0.88, "text-block", "EC254 GT"),
    ]
    adlg = AutoDetectDialog(regs, has_current_product=False)
    check(adlg.f_new_product.isChecked(),
          "AutoDetectDialog defaults to 'Create new product' when none active")
    check(len(adlg._current_selected()) == 3, "all 3 regions checked by default")
    adlg._check_where(lambda r: r.role == "dimension_table")
    check(len(adlg._current_selected()) == 1, "Tables-only filter narrows selection to 1")
    adlg._check_where(lambda _r: True)
    adlg._accept()
    check(len(adlg.selected_regions) == 3 and adlg.create_new_product,
          "AutoDetectDialog returns accepted regions and new-product flag")
    adlg.close()

    # PdfView preview overlays (PreviewItem) render and clear cleanly.
    view = PdfView()
    view.set_preview_regions(regs)
    previews = [it for it in view._scene.items() if isinstance(it, PreviewItem)]
    check(len(previews) == 3, f"PdfView rendered {len(previews)} PreviewItem overlays")
    view.set_preview_regions([])
    previews_after = [it for it in view._scene.items() if isinstance(it, PreviewItem)]
    check(len(previews_after) == 0, "PdfView cleared PreviewItem overlays")
    view.close()

    # MainWindow boots cleanly with new auto-detect actions wired.
    win = MainWindow()
    check(hasattr(win, "act_auto_detect") and hasattr(win, "act_auto_detect_tables")
          and hasattr(win, "act_auto_detect_batch"),
          "MainWindow wired Auto-Detect single + batch actions")

    # (C) Interactive drag & resize handles on selected rect AnnotationItem.
    from PySide6.QtCore import QPointF, QRectF
    from catalog_digitizer.models import Annotation, Product, Project, STATUS_COMPLETE
    from catalog_digitizer.ui.pdf_view import AnnotationItem, RENDER_SCALE

    ann = Annotation(product_id="p1", page=0, kind="rect",
                     rect=[50.0, 60.0, 200.0, 140.0], role="spec_table")
    item = AnnotationItem(ann, RENDER_SCALE)
    view._scene.setSceneRect(QRectF(0, 0, 595 * RENDER_SCALE, 842 * RENDER_SCALE))
    view._scene.addItem(item)
    item.setSelected(True)
    check(item.hit_handle(QPointF(50 * RENDER_SCALE, 60 * RENDER_SCALE), 1.0) == "nw",
          "AnnotationItem hit_handle detects NW corner")
    check(item.hit_handle(QPointF(200 * RENDER_SCALE, 140 * RENDER_SCALE), 1.0) == "se",
          "AnnotationItem hit_handle detects SE corner")
    check(item.hit_handle(QPointF(125 * RENDER_SCALE, 100 * RENDER_SCALE), 1.0) == "move",
          "AnnotationItem hit_handle detects interior move")
    # Simulate SE resize drag + body move via PdfView helpers.
    view._edit_item = item
    view._edit_mode = "se"
    view._edit_orig_rect = QRectF(item._rect)
    view._edit_start_pos = QPointF(200 * RENDER_SCALE, 140 * RENDER_SCALE)
    resized = view._compute_edited_rect(QPointF(240 * RENDER_SCALE, 160 * RENDER_SCALE))
    check(abs(resized.right() - 240 * RENDER_SCALE) < 1e-6
          and abs(resized.bottom() - 160 * RENDER_SCALE) < 1e-6,
          "SE handle resize expands bottom-right cleanly")
    view._edit_mode = "move"
    view._edit_orig_rect = QRectF(item._rect)
    view._edit_start_pos = QPointF(100 * RENDER_SCALE, 100 * RENDER_SCALE)
    moved = view._compute_edited_rect(QPointF(120 * RENDER_SCALE, 115 * RENDER_SCALE))
    check(abs(moved.left() - 70 * RENDER_SCALE) < 1e-6
          and abs(moved.top() - 75 * RENDER_SCALE) < 1e-6,
          "body drag translates rectangle cleanly")
    view._cancel_editing()

    # (E) Review-by-Exception warnings, ReviewQueuePanel filter, and Supplier Profile.
    proj = Project(pdf_path="dummy.pdf", supplier="Modutech")
    p_ok = proj.add_product(Product(title="MP80 C"))
    proj.annotations.extend([
        Annotation(product_id=p_ok.id, page=0, rect=[10, 10, 100, 100], role="product_image"),
        Annotation(product_id=p_ok.id, page=0, rect=[10, 120, 200, 220], role="spec_table"),
    ])
    p_bad = proj.add_product(Product(title=""))
    proj.annotations.append(
        Annotation(product_id=p_bad.id, page=1, rect=[10, 10, 100, 50], role="description")
    )
    check(proj.product_warnings(p_ok) == [], "complete product has zero warnings")
    warns = proj.product_warnings(p_bad)
    check(any("title" in w.lower() for w in warns)
          and any("table" in w.lower() for w in warns),
          f"incomplete product flagged with review warnings: {warns}")

    win.queue.refresh(proj, p_ok.id)
    check("1 flagged" in win.queue.summary.text(),
          f"ReviewQueuePanel summary reports flagged count: {win.queue.summary.text()!r}")
    idx_warn = win.queue.filter_combo.findData("__warnings__")
    win.queue.filter_combo.setCurrentIndex(idx_warn)
    check(win.queue.tree.topLevelItemCount() == 1
          and win.queue.tree.topLevelItem(0).data(0, 0x0100) == p_bad.id,
          "ReviewQueuePanel 'Needs review' filter isolates only flagged product")
    p_bad.status = STATUS_COMPLETE
    win.queue.refresh(proj, None)
    check(win.queue.tree.topLevelItemCount() == 0,
          "marking flagged product complete clears it from Needs review")

    # Supplier Profile export/import round-trip.
    prof_tmp = tempfile.mkdtemp(prefix="catdig_prof_")
    try:
        prof_path = os.path.join(prof_tmp, "modutech.profile.json")
        proj.settings["skip_table_patterns"] = ["diameter of idling rollers"]
        proj.settings["protected_words"] = ["Modubelt"]
        proj.export_profile(prof_path)
        proj2 = Project(pdf_path="other.pdf")
        proj2.import_profile(prof_path)
        check(proj2.supplier == "Modutech"
              and proj2.settings["skip_table_patterns"] == ["diameter of idling rollers"]
              and proj2.settings["protected_words"] == ["Modubelt"],
              "Supplier Profile export/import round-trip preserved rules")
    finally:
        shutil.rmtree(prof_tmp, ignore_errors=True)

    win.close()
    for w in (tdlg, adlg, view, win):
        w.deleteLater()
    _QT_APP.processEvents()


def test_end_to_end_pdf_and_opencv():
    print("== end-to-end PDF + OpenCV raster grid & page auto-detect ==")
    if not _HAS_FULL_STACK:
        print("  skip: full PDF/OpenCV end-to-end tests "
              "(install requirements.txt to run them)")
        return
    import cv2
    from catalog_digitizer.pdfcompat import fitz

    from PIL import Image
    from catalog_digitizer.processing import layout, tables

    tmp = tempfile.mkdtemp(prefix="catdig_spartan_")
    try:
        # 1. Build a synthetic rasterized table image (NO vector PDF lines!)
        #    and verify _detect_raster_grid recovers the 4x3 grid.
        img = np.full((320, 480, 3), 255, dtype=np.uint8)
        # Draw 4 rows x 3 cols with black 2px lines
        for r in range(5):
            y = 20 + r * 70
            cv2.line(img, (20, y), (460, y), (0, 0, 0), 2)
        for c in range(4):
            x = 20 + c * 146
            cv2.line(img, (x, 20), (x, 300), (0, 0, 0), 2)
        clip = fitz.Rect(50, 100, 50 + 480 * 72 / 200, 100 + 320 * 72 / 200)
        grid = tables._detect_raster_grid(img, clip, dpi=200)
        check(grid and grid["source"] == "opencv-grid"
              and len(grid["bboxes"]) == 4 and len(grid["bboxes"][0]) == 3,
              f"OpenCV raster grid detected 4x3 cells with zero PDF vectors: "
              f"{grid['source'] if grid else None}")

        # 2. Horizontal-rules-only ("booktabs") table -> opencv-rows+whitespace.
        h_only = np.full((320, 480, 3), 255, dtype=np.uint8)
        for r in range(5):
            y = 20 + r * 70
            cv2.line(h_only, (20, y), (460, y), (80, 80, 80), 2)
        h_grid = tables._detect_raster_grid(h_only, clip, dpi=200)
        check(h_grid and h_grid["source"] == "opencv-rows+whitespace"
              and len(h_grid["row_bands"]) == 4,
              f"OpenCV detected horizontal-rules-only row bands: {h_grid}")

        # 3. Full catalog page -> detect_page_objects finds title, description,
        #    photo, ruled table, borderless spec list, and rejects outer frame.
        pdf_path = os.path.join(tmp, "auto.pdf")
        photo_path = os.path.join(tmp, "photo.png")
        arr = np.zeros((120, 160, 3), dtype=np.uint8)
        arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = 35, 110, 200
        arr[25:95, 35:125, 0] = 210
        Image.fromarray(arr).save(photo_path)

        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        # Outer decorative page border (must be ignored by >=75% frame filter!)
        page.draw_rect(fitz.Rect(15, 15, 580, 827), color=(0.5, 0.5, 0.5), width=1)
        page.insert_text((50, 60), "EC254 GT Friction Top", fontsize=22)
        page.insert_textbox(
            fitz.Rect(50, 82, 420, 140),
            "Close surface friction-top modular belt for inclined conveying. "
            "FDA and EU approved materials, excellent cleanability.",
            fontsize=10,
        )
        page.insert_image(fitz.Rect(60, 165, 220, 285), filename=photo_path)
        # Mixed-font table caption ("EC254 GT" bold + "Technical Information")
        # must NOT become a bogus Description annotation.
        page.insert_text((50, 322), "EC254 GT", fontsize=12)
        page.insert_text((115, 322), "Technical Information", fontsize=10)
        # Ruled table 3x4
        x0, y0, cw, rh = 50, 330, 120, 26
        rows = [
            ["Material", "PP", "POM"],
            ["Pitch", "25.4 mm", "25.4 mm"],
            ["Belt Strength", "14000 N/m", "24000 N/m"],
            ["Belt Weight", "5.2 kg/m2", "7.4 kg/m2"],
        ]
        for r in range(5):
            page.draw_line((x0, y0 + r * rh), (x0 + 3 * cw, y0 + r * rh))
        for c in range(4):
            page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + 4 * rh))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                page.insert_text((x0 + c * cw + 5, y0 + r * rh + 17), text, fontsize=9)
        # Borderless spec list
        for i, (k, v) in enumerate([("Pitch:", "25.4 mm"), ("Flight:", "No"),
                                    ("Color:", "Blue"), ("Cleanability:", "Good")]):
            y = 500 + i * 20
            page.insert_text((50, y), k, fontsize=10)
            page.insert_text((170, y), v, fontsize=10)
        # Wide low-profile horizontal CAD cross-section drawing (h ~ 22pt)
        for k in range(10):
            gx = 80 + k * 20
            page.draw_rect(fitz.Rect(gx, 620, gx + 16, 636), color=(0.2, 0.2, 0.2), width=0.8)
        page.draw_line((80, 642), (276, 642), color=(0.3, 0.3, 0.3), width=0.6)
        # Heading + bullet list should merge into ONE feature_list (not separate description)
        page.insert_text((50, 690), "Product Features and Functional Benefits", fontsize=11)
        page.insert_text((50, 706), "- Close surface with negative pyramid pattern.", fontsize=9)
        page.insert_text((50, 718), "- Friction top prevents slipping on inclines.", fontsize=9)
        page.insert_text((50, 730), "- Easy to clean flat underside design.", fontsize=9)
        # Footer URL + page number (must be ignored)
        page.insert_text((440, 805), "www.modutech.com.tr", fontsize=8)
        page.insert_text((550, 805), "23", fontsize=9)
        doc.save(pdf_path)
        doc.close()

        detected = layout.detect_page_objects(pdf_path, 0)
        roles = [d.role for d in detected]
        check("title" in roles, f"auto-detected title (roles={roles})")
        check("description" in roles, f"auto-detected description (roles={roles})")
        check("product_image" in roles, f"auto-detected product_image (roles={roles})")
        check("technical_drawing" in roles,
              f"auto-detected wide low-profile CAD drawing (roles={roles})")
        check("feature_list" in roles,
              f"auto-detected merged heading+bullets feature_list (roles={roles})")
        check(sum(1 for r in roles if r in ("spec_table", "dimension_table")) >= 2,
              f"auto-detected both ruled and borderless tables (roles={roles})")
        check(all("modutech.com.tr" not in (d.summary or "").lower() for d in detected),
              "footer URL excluded from detections")
        check(all("technical information" not in (d.summary or "").lower()
                  for d in detected if d.role == "description"),
              "table section caption excluded from Description detections")
        check(all(not layout.is_outer_frame(d.rect, 595, 842) for d in detected),
              "outer page frame filtered out of detections")

        # Passing existing_rects prevents duplicate proposals.
        again = layout.detect_page_objects(
            pdf_path, 0, existing_rects=[d.rect for d in detected])
        check(len(again) == 0, "re-running with existing_rects returns no duplicates")

        # (E) Supplier Profile `skip_table_patterns` skips matching tables cleanly.
        filtered = layout.detect_page_objects(
            pdf_path, 0, skip_table_patterns=["belt strength"])
        tbl_all = [d for d in detected if d.role in ("spec_table", "dimension_table")]
        tbl_flt = [d for d in filtered if d.role in ("spec_table", "dimension_table")]
        check(len(tbl_flt) == len(tbl_all) - 1,
              f"skip_table_patterns dropped matching table ({len(tbl_all)} -> {len(tbl_flt)})")

        # (A) Auto-foreground isolation strips detached corner logo while
        # preserving the main blue product photo.
        from catalog_digitizer.processing import image_ops
        canvas = np.full((260, 260, 3), 255, dtype=np.uint8)
        # Main product subject (blue belt block in center)
        canvas[65:210, 45:205] = [35, 105, 195]
        # Detached top-right corner brand logo (small red emblem)
        canvas[12:34, 215:248] = [180, 25, 30]
        cleaned = image_ops.isolate_foreground(canvas, threshold=247)
        check(int(cleaned[12:34, 215:248].min()) == 255,
              "isolate_foreground whitened detached top-right corner logo")
        check(int(cleaned[120, 120, 2]) == 195,
              "isolate_foreground preserved main product subject pixels")
        # Full-bleed image must remain completely untouched.
        full_bleed = np.full((200, 200, 3), 120, dtype=np.uint8)
        check(np.array_equal(image_ops.isolate_foreground(full_bleed), full_bleed),
              "isolate_foreground leaves full-bleed photos untouched")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    test_whitespace_projection()
    test_header_flattening()
    test_layout_heuristics()
    test_dialogs_offscreen()
    test_end_to_end_pdf_and_opencv()
    print(f"\nALL {PASS} SPARTAN CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
