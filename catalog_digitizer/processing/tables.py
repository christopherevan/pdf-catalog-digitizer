"""Table extraction inside an annotated rectangle, via pdfplumber + OpenCV.

Uses a 3-tier geometry cascade inspired by SPARTAN (OpenCV heuristics +
modular OCR):

  1. Vector ruling lines via pdfplumber (exact for born-digital ruled tables).
  2. OpenCV morphological line-segment & shaded-band grid detection on a
     disposable binarized copy of the rendered crop (unlocks scanned tables,
     rasterized tables, and horizontal-rules-only "booktabs" tables).
  3. Vertical whitespace projection over OCR line boxes (alignment-agnostic
     column discovery for borderless spec lists and right-aligned numeric
     tables).

Text recognition always runs on the clean, un-binarized >=600 DPI RGB render
so anti-aliasing gradients are preserved; dark-background header cells that
whole-table OCR missed are individually inverted and re-read.

In hybrid mode, broken embedded fonts are handled by *font forensics* rather
than by trusting cell text: each font is judged on its aggregate text across
the whole page, and any cell containing a character from a broken font - plus
any empty cell when broken fonts are present - is re-read via per-cell OCR.
"""

from __future__ import annotations

import math

import numpy as np

from ..mapping import normalize
from ..pdfcompat import fitz
from . import image_ops, ocr

_FALLBACK_SETTINGS = {
    "vertical_strategy": "text",
    "horizontal_strategy": "text",
    "intersection_tolerance": 5,
}

_CELL_PAD = 2.0        # pt added around a cell before re-reading it
_LAST_COL_PAD = 6.0    # extra right padding: rightmost column is the one
                       # most often clipped by the user's selection edge
_MAX_REREADS = 100     # bound OCR work on pathological tables
_SUSPECT_SYMS = set("[\\]^_`{|}~")


def _font_broken(sample: str) -> bool:
    """Judge a font by everything it renders on the page."""
    if not sample.strip():
        return False
    if ocr.looks_garbled(sample):
        return True
    chars = [c for c in sample if not c.isspace()]
    if not chars:
        return False
    # Shifted encodings sprinkle bracket-class symbols through prose;
    # no real catalog font renders >8% of its output as these.
    sym = sum(1 for c in chars if c in _SUSPECT_SYMS)
    return sym / len(chars) > 0.08


def _best_table(tables: list):
    """Pick the found table with the most filled cells.
    Returns (table, extracted_rows) or None."""
    best, best_score = None, 0
    for t in tables or []:
        try:
            data = t.extract()
        except Exception:
            continue
        score = sum(1 for row in data for c in row if c not in (None, ""))
        if score > best_score:
            best, best_score = (t, data), score
    return best


def _clean_cell_text(text: str) -> str:
    """Normalize OCR symbols and per-line spacing while preserving explicit
    vertical linebreaks between stacked values inside a cell."""
    if not text:
        return ""
    text = ocr.normalize_ocr_symbols(str(text))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _cell_bbox(bboxes: list, r: int, c: int):
    """Cell bbox, reconstructed from the row/column extents when pdfplumber
    reports None for an unmerged empty cell.

    Returns None when `(r, c)` is covered by a `colspan` or `rowspan` merged
    cell elsewhere in `bboxes` so spanned slots are never double-read or
    sliced in half.
    """
    row = bboxes[r] if r < len(bboxes) else None
    bb = row[c] if row and c < len(row) else None
    if bb:
        return bb
    col = [rw[c] for rw in bboxes if rw and c < len(rw) and rw[c]]
    ys = [b for b in (row or []) if b]
    if not col or not ys:
        return None
    # Use the narrowest cell in column `c` and shortest cell in row `r` so
    # neighboring colspan/rowspan cells do not inflate the reconstructed box.
    narrow = min(col, key=lambda b: b[2] - b[0])
    short = min(ys, key=lambda b: b[3] - b[1])
    cand = (narrow[0], short[1], narrow[2], short[3])
    mx = (cand[0] + cand[2]) / 2.0
    my = (cand[1] + cand[3]) / 2.0
    for rw in bboxes:
        for ob in (rw or ()):
            if ob and ob[0] <= mx <= ob[2] and ob[1] <= my <= ob[3]:
                return None
    return cand


def _reread_cells(pdf_path: str, page_no: int, data: list, bboxes: list,
                  offset: tuple, targets: set, text_garbled: set,
                  ncols: int, ocr_engine: str, dpi: int, info: dict) -> None:
    px0, ptop = offset
    doc = fitz.open(pdf_path)
    try:
        page_rect = doc[page_no].rect
        for r, c in sorted(targets)[:_MAX_REREADS]:
            original = (data[r][c] or "").strip()
            bb = _cell_bbox(bboxes, r, c)
            if bb is None:
                if original and ocr.looks_garbled(original):
                    data[r][c] = ""
                    info["unreadable_cells"] += 1
                continue
            right_pad = _LAST_COL_PAD if c == ncols - 1 else _CELL_PAD
            cell = fitz.Rect(bb[0] - px0 - _CELL_PAD, bb[1] - ptop - _CELL_PAD,
                             bb[2] - px0 + right_pad, bb[3] - ptop + _CELL_PAD)
            cell &= page_rect
            rect = [cell.x0, cell.y0, cell.x1, cell.y1]

            # MuPDF second opinion - only where the *text* looked garbled but
            # the font is not known-broken. A broken font decodes identically
            # wrong in MuPDF, and plausible-looking wrong text must not win.
            if (r, c) in text_garbled:
                text = doc[page_no].get_text("text", clip=cell).strip()
                if text and not ocr.looks_garbled(text):
                    data[r][c] = text
                    info["recovered_cells"] += 1
                    info["engines"].add("pdf-text-mupdf")
                    continue

            result = None
            if ocr_engine != "text-only":
                engine = "auto" if ocr_engine == "auto" else ocr_engine
                # Cells are tiny; 600 DPI puts even 6 pt type at the
                # recognizer's preferred glyph height. Cheap on GPU.
                result = ocr.raster_ocr(doc, page_no, rect, engine=engine,
                                        dpi=max(dpi, 600))
            if (result and result["text"]
                    and not ocr.looks_garbled(result["text"])):
                new = _clean_cell_text(result["text"])
                if new != original:
                    info["recovered_cells"] += 1
                info["engines"].add(result["engine"])
                data[r][c] = new
            else:
                if result is None and ocr_engine != "text-only":
                    info["ocr_missing"] = True
                if original and ocr.looks_garbled(original):
                    data[r][c] = ""  # noise helps nobody downstream
                    info["unreadable_cells"] += 1
                elif original:
                    # OCR could not verify, but the text layer looked sane -
                    # keeping it beats blanking a plausible value.
                    info["unverified_cells"] = info.get("unverified_cells", 0) + 1
    finally:
        doc.close()


def _new_info(mode: str) -> dict:
    return {"mode": mode, "garbled_cells": 0, "suspect_cells": 0,
            "recovered_cells": 0, "unreadable_cells": 0,
            "broken_fonts": [], "engines": set()}


def extract_table(pdf_path: str, page_no: int, rect: list,
                  ocr_engine: str = "auto", dpi: int = 300,
                  mode: str = "hybrid"):
    """Returns (rows, info): normalized rows (list of list of str) or None,
    plus extraction bookkeeping.

    mode="ocr": all cell content comes from one OCR pass over the region
    raster - immune to every text-layer pathology (broken fonts, dropped
    chars, phantom rows from double text layers). Vector ruling lines still
    provide the grid when present; otherwise the grid is reconstructed by
    clustering the OCR line boxes. Falls back to hybrid when no OCR engine
    is installed.

    mode="hybrid": exact text layer where fonts are healthy, with per-cell
    OCR recovery driven by font forensics.
    """
    if mode == "ocr" and ocr_engine != "text-only":
        rows, info = _extract_table_ocr(pdf_path, page_no, rect,
                                        ocr_engine, dpi)
        if rows is not None:
            return rows, info
    return _extract_table_hybrid(pdf_path, page_no, rect, ocr_engine, dpi)


def _extract_table_ocr(pdf_path: str, page_no: int, rect: list,
                       ocr_engine: str, dpi: int):
    import pdfplumber

    info = _new_info("ocr")
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_no]
        px0, ptop, px1, pbottom = page.bbox
        x0 = max(rect[0] + px0, px0)
        top = max(rect[1] + ptop, ptop)
        x1 = min(rect[2] + px0, px1)
        bottom = min(rect[3] + ptop, pbottom)
        if x1 - x0 < 2 or bottom - top < 2:
            return None, _finish(info)
        region = page.crop((x0, top, x1, bottom))
        # Tier 1: vector ruling lines (born-digital ruled tables).
        # Text-alignment grids are intentionally skipped here because they
        # inherit phantom rows from double text layers.
        found = _best_table(region.find_tables())
        bboxes = [list(row.cells) for row in found[0].rows] if found else None
        bbox_offset = (px0, ptop)

    ocr_dpi = max(dpi, 600)
    doc = fitz.open(pdf_path)
    try:
        page_rect = doc[page_no].rect
        clip = fitz.Rect(*rect) & page_rect
        if clip.is_empty:
            return None, _finish(info)

        # Render once at a moderate DPI for OpenCV raster geometry + dark-cell
        # luminance checks (disposable copy; OCR still reads the clean >=600
        # DPI RGB render via raster_ocr_boxes).
        geom_dpi = 200
        try:
            geom_arr = image_ops.render_region(doc, page_no, rect, dpi=geom_dpi)
        except Exception:
            geom_arr = None

        row_bands = None
        if bboxes:
            info["geometry"] = "vector-lines"
        elif geom_arr is not None:
            # Tier 2: SPARTAN OpenCV morphological line / shaded-band detector.
            raster = _detect_raster_grid(geom_arr, clip, dpi=geom_dpi)
            if raster:
                if raster.get("bboxes"):
                    bboxes = raster["bboxes"]
                    bbox_offset = (0.0, 0.0)
                    info["geometry"] = raster["source"]
                elif raster.get("row_bands"):
                    row_bands = raster["row_bands"]
                    info["geometry"] = raster["source"]

        engine = "auto" if ocr_engine == "auto" else ocr_engine
        # Whole-table pass at >=600 DPI. The detector downscales to
        # max_side_len regardless, but recognition crops from the full-
        # resolution render - measured to be where word spacing is won or
        # lost, at negligible extra cost.
        res = ocr.raster_ocr_boxes(doc, page_no, rect, engine=engine,
                                   dpi=ocr_dpi)
        if res is None:
            info["ocr_missing"] = True
            return None, _finish(info)
        info["engines"].add(res["engine"])
        boxes = res["boxes"]
        if not boxes and not bboxes:
            return None, _finish(info)

        if bboxes:
            data = _boxes_into_cells(boxes, bboxes, bbox_offset)
            # White-on-dark table headers (e.g. red/navy banner rows atop a
            # mostly-white table) are not inverted by the whole-table mean
            # check in _prep_for_ocr. Re-read any empty dark cells directly.
            if geom_arr is not None:
                _recover_dark_cells(
                    doc, page_no, data, bboxes, bbox_offset,
                    geom_arr, clip, geom_dpi, engine, ocr_dpi, info)
        else:
            info.setdefault("geometry", "whitespace-projection")
            data = _cluster_boxes(boxes, row_bands=row_bands)
    finally:
        doc.close()

    rows = normalize(data)
    rows = [r for r in rows if any(c.strip() for c in r)]
    if rows:
        keep = [i for i in range(len(rows[0]))
                if any(r[i].strip() for r in rows)]
        rows = [[r[i] for i in keep] for r in rows]
    return (rows or None), _finish(info)


def _cluster_1d(coords: list, tol: float) -> list[float]:
    """Merge sorted 1D coordinates within `tol` into averaged positions."""
    if not coords:
        return []
    ordered = sorted(coords)
    groups = [[ordered[0]]]
    for v in ordered[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / len(g) for g in groups]


def _detect_raster_grid(arr: np.ndarray, clip, dpi: int = 200) -> dict | None:
    """SPARTAN-inspired OpenCV morphological line & shaded-band grid detector.

    Runs on a disposable grayscale/binary copy of the crop so OCR inputs stay
    untouched. Returns one of:
      - {"bboxes": [[(x0, y0, x1, y1), ...], ...], "source": "opencv-grid"}
        when both horizontal and vertical ruling lines form a grid;
      - {"row_bands": [(y0, y1), ...], "source": "opencv-rows+whitespace"}
        when only horizontal rules or shaded row bands are present (e.g.
        modern "booktabs" / zebra-striped catalog tables);
      - None when the table is purely borderless.
    Coordinates are returned in PDF points (same space as `clip`).
    """
    try:
        import cv2
    except Exception:
        return None
    if arr is None or arr.ndim < 2:
        return None
    h, w = arr.shape[:2]
    if h < 24 or w < 24:
        return None

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr.copy()
    zoom = dpi / 72.0

    # Adaptive thresholding captures both dark lines on light backgrounds and
    # light hairlines inside dark colored header bars.
    blk = max(11, int(round(dpi * 0.08)) | 1)
    dark_ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, 10)
    # White divider lines inside dark red/grey filled table cells have bright
    # pixels themselves (gray > 200) surrounded by a darker local neighborhood.
    local_mean = cv2.blur(gray, (blk, blk))
    light_lines = cv2.adaptiveThreshold(
        255 - gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, 10)
    light_lines = cv2.bitwise_and(
        light_lines, (local_mean < 195).astype(np.uint8) * 255)
    mask = cv2.bitwise_or(dark_ink, light_lines)

    # Morphological line extraction (horizontal & vertical structuring kernels).
    hk_len = max(20, int(w * 0.14))
    vk_len = max(16, int(h * 0.14))
    h_mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk_len, 1)))
    v_mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_len)))
    h_mask = cv2.dilate(h_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    v_mask = cv2.dilate(v_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))

    # Collect horizontal line y-positions with substantial horizontal span.
    h_ys = []
    num_l, _lbl, stats, _cen = cv2.connectedComponentsWithStats(h_mask)
    min_h_span = max(24, int(w * 0.30))
    for i in range(1, num_l):
        lw = stats[i, cv2.CC_STAT_WIDTH]
        lh = stats[i, cv2.CC_STAT_HEIGHT]
        if lw >= min_h_span and lh <= max(10, int(h * 0.04)):
            h_ys.append(stats[i, cv2.CC_STAT_TOP] + lh / 2.0)

    # Collect vertical line x-positions with substantial vertical span.
    v_xs = []
    num_l, _lbl, stats, _cen = cv2.connectedComponentsWithStats(v_mask)
    min_v_span = max(20, int(h * 0.25))
    for i in range(1, num_l):
        lw = stats[i, cv2.CC_STAT_WIDTH]
        lh = stats[i, cv2.CC_STAT_HEIGHT]
        if lh >= min_v_span and lw <= max(10, int(w * 0.04)):
            v_xs.append(stats[i, cv2.CC_STAT_LEFT] + lw / 2.0)

    h_lines = _cluster_1d(h_ys, max(4.0, h * 0.012))
    v_lines = _cluster_1d(v_xs, max(4.0, w * 0.012))

    # Also check for shaded/zebra row bands when explicit rules are sparse.
    if len(h_lines) < 3:
        band_ys = _detect_shaded_row_edges(gray)
        if len(band_ys) >= 3:
            h_lines = _cluster_1d(h_lines + band_ys, max(4.0, h * 0.012))

    # Pad outer table bounds ONLY when real content sits outside outermost
    # interior rules (open-sided tables), not when the user left white margin.
    margin_px = max(10, int(min(h, w) * 0.04))
    if len(h_lines) >= 2:
        top_y = int(h_lines[0])
        bot_y = int(h_lines[-1])
        if top_y > margin_px and float((gray[:max(1, top_y - 3), :] < 200).mean()) > 0.015:
            h_lines = [0.0] + h_lines
        if h - bot_y > margin_px and float((gray[min(h - 1, bot_y + 3):, :] < 200).mean()) > 0.015:
            h_lines = h_lines + [float(h)]
    if len(v_lines) >= 2:
        left_x = int(v_lines[0])
        right_x = int(v_lines[-1])
        if left_x > margin_px and float((gray[:, :max(1, left_x - 3)] < 200).mean()) > 0.015:
            v_lines = [0.0] + v_lines
        if w - right_x > margin_px and float((gray[:, min(w - 1, right_x + 3):] < 200).mean()) > 0.015:
            v_lines = v_lines + [float(w)]

    # Drop sliver bands (< 6px tall or wide) caused by double borders.
    min_cell_px = max(6.0, dpi * 0.035)
    ys = [h_lines[0]] if h_lines else []
    for y in h_lines[1:]:
        if y - ys[-1] >= min_cell_px:
            ys.append(y)
    xs = [v_lines[0]] if v_lines else []
    for x in v_lines[1:]:
        if x - xs[-1] >= min_cell_px:
            xs.append(x)

    if len(ys) >= 3 and len(xs) >= 3:
        bboxes = []
        for r in range(len(ys) - 1):
            row_cells = []
            y0 = clip.y0 + ys[r] / zoom
            y1 = clip.y0 + ys[r + 1] / zoom
            for c in range(len(xs) - 1):
                x0 = clip.x0 + xs[c] / zoom
                x1 = clip.x0 + xs[c + 1] / zoom
                row_cells.append((x0, y0, x1, y1))
            bboxes.append(row_cells)
        return {"bboxes": bboxes, "source": "opencv-grid"}

    if len(ys) >= 3:
        bands = [(clip.y0 + ys[r] / zoom, clip.y0 + ys[r + 1] / zoom)
                 for r in range(len(ys) - 1)]
        return {"row_bands": bands, "source": "opencv-rows+whitespace"}

    return None


def _detect_shaded_row_edges(gray: np.ndarray) -> list[float]:
    """Find horizontal transitions between alternating shaded/colored table
    bands (zebra striping or dark header bars)."""
    h, w = gray.shape
    if h < 30 or w < 30:
        return []
    # Use the 75th percentile per scanline so dark text glyphs don't pull the
    # background brightness estimate down.
    bg_profile = np.percentile(gray, 75, axis=1).astype(np.float32)
    diff = np.abs(np.diff(bg_profile))
    edges = [float(y + 1) for y in range(len(diff)) if diff[y] >= 12.0]
    return _cluster_1d(edges, max(4.0, h * 0.012))


def _recover_dark_cells(doc, page_no: int, data: list, bboxes: list,
                        offset: tuple, geom_arr: np.ndarray, clip,
                        geom_dpi: int, engine: str, ocr_dpi: int,
                        info: dict) -> None:
    """Re-OCR light-on-dark and light-on-medium-grey cells (e.g. white text
    on red, navy, or grey cells) individually with border inset and polarity
    inversion.

    Whole-table OCR runs un-inverted on a mostly-white table, so white-on-red
    headers are often missed completely and white-on-grey unit cells are read
    with degraded contrast (e.g. "N/mIb/ft", "0。 °F"). Insetting inside the
    ruling lines also prevents empty colored cells from picking up grid
    borders as stray "_" characters.
    """
    if geom_arr is None or geom_arr.size == 0:
        return
    px0, ptop = offset
    zoom = geom_dpi / 72.0
    gh, gw = geom_arr.shape[:2]
    page_rect = doc[page_no].rect
    recovered = 0

    for r, row in enumerate(data):
        for c, val in enumerate(row):
            bb = _cell_bbox(bboxes, r, c)
            if bb is None:
                continue
            cx0, cy0 = bb[0] - px0, bb[1] - ptop
            cx1, cy1 = bb[2] - px0, bb[3] - ptop
            cw, ch = cx1 - cx0, cy1 - cy0
            if cw < 4.0 or ch < 4.0:
                continue
            # Inset strictly inside cell borders so white ruling lines around
            # empty or filled colored cells are never read as "_" or "|".
            inset_x = min(1.5, cw * 0.10)
            inset_y = min(1.5, ch * 0.12)
            icx0, icy0 = cx0 + inset_x, cy0 + inset_y
            icx1, icy1 = cx1 - inset_x, cy1 - inset_y
            ix0 = max(0, int((icx0 - clip.x0) * zoom))
            iy0 = max(0, int((icy0 - clip.y0) * zoom))
            ix1 = min(gw, int((icx1 - clip.x0) * zoom))
            iy1 = min(gh, int((icy1 - clip.y0) * zoom))
            if ix1 - ix0 < 4 or iy1 - iy0 < 4:
                continue
            patch = geom_arr[iy0:iy1, ix0:ix1]
            # Skip solid/empty colored cells so borders can never emit "_".
            if not ocr.has_visible_glyphs(patch):
                continue
            # Re-read any light-on-dark/grey cell (empty OR previously read
            # un-inverted with degraded contrast during the whole-table pass).
            if not ocr.is_light_on_dark(patch):
                continue
            cell = fitz.Rect(icx0, icy0, icx1, icy1) & page_rect
            if cell.is_empty or cell.width < 2.0 or cell.height < 2.0:
                continue
            res = ocr.raster_ocr(doc, page_no,
                                 [cell.x0, cell.y0, cell.x1, cell.y1],
                                 engine=engine, dpi=ocr_dpi)
            if res and res.get("text"):
                cleaned = _clean_cell_text(res["text"])
                if cleaned:
                    data[r][c] = cleaned
                    recovered += 1
                    info["engines"].add(res["engine"])
                    if recovered >= 64:
                        return


def _boxes_into_cells(boxes: list, bboxes: list, offset: tuple) -> list:
    """Distribute OCR line boxes into a ruled grid by center point, preserving
    vertical linebreaks between stacked lines inside each cell."""
    px0, ptop = offset
    nrows = len(bboxes)
    ncols = max((len(r) for r in bboxes), default=0)
    grid = [[[] for _ in range(ncols)] for _ in range(nrows)]
    for box in boxes:
        bx0, by0, bx1, by1, _text = box
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        for r in range(nrows):
            for c in range(ncols):
                bb = _cell_bbox(bboxes, r, c)
                if bb and (bb[0] - px0 <= cx <= bb[2] - px0
                           and bb[1] - ptop <= cy <= bb[3] - ptop):
                    grid[r][c].append(box)
                    break
            else:
                continue
            break
    out = []
    for row in grid:
        out_row = []
        for cell in row:
            if not cell:
                out_row.append("")
                continue
            lines = []
            for _lx0, _ly0, _lx1, _ly1, members in ocr._line_group(cell):
                line_txt = " ".join(m[4] for m in members).strip()
                if line_txt:
                    lines.append(line_txt)
            out_row.append(_clean_cell_text("\n".join(lines)))
        out.append(out_row)
    return out


def _whitespace_column_bounds(boxes: list, med_h: float,
                              min_gap: float | None = None) -> list[tuple[float, float]]:
    """SPARTAN column whitespace analysis (1D vertical projection profile).

    Finds continuous vertical whitespace valleys separating columns across
    `boxes`. Because it detects *empty gutters* rather than left edges, it
    handles left-aligned, centered, and right-aligned numeric columns equally
    well without chaining drift. Full-width banner boxes (>72% of table span)
    are excluded from the occupancy mask so headers cannot bridge real gutters.
    """
    if not boxes:
        return []
    min_x = min(b[0] for b in boxes)
    max_x = max(b[2] for b in boxes)
    span = max_x - min_x
    if span <= 1.0:
        return [(min_x, max_x)]

    # Exclude full-width banner boxes that are alone on their row so they
    # don't fill in the whitespace valleys between data columns.
    non_banner = [b for b in boxes if (b[2] - b[0]) < 0.72 * span]
    proj_boxes = non_banner if len(non_banner) >= 2 else boxes

    step = 0.5  # half-point resolution
    n_bins = int(math.ceil(span / step)) + 2
    occ = [0] * n_bins
    for bx0, _by0, bx1, _by1, _text in proj_boxes:
        bw = bx1 - bx0
        # Tiny inset avoids OCR quad padding falsely bridging narrow gutters.
        inset = min(0.75, bw * 0.08) if bw > 4.0 else 0.0
        i0 = max(0, int((bx0 + inset - min_x) / step))
        i1 = min(n_bins - 1, int((bx1 - inset - min_x) / step))
        for i in range(i0, i1 + 1):
            occ[i] += 1

    occupied = [i for i, v in enumerate(occ) if v > 0]
    if not occupied:
        return [(min_x, max_x)]
    first_i, last_i = occupied[0], occupied[-1]

    gap_pt = min_gap if min_gap is not None else max(4.0, 0.45 * med_h)
    gap_bins = max(1, int(round(gap_pt / step)))

    # Collect zero-occupancy runs strictly inside the occupied span.
    cuts = []
    i = first_i
    while i <= last_i:
        if occ[i] == 0:
            j = i
            while j <= last_i and occ[j] == 0:
                j += 1
            if j - i >= gap_bins:
                cuts.append(min_x + ((i + j - 1) / 2.0) * step)
            i = j
        else:
            i += 1

    edges = [min_x - 1.0] + cuts + [max_x + 1.0]
    return [(edges[k], edges[k + 1]) for k in range(len(edges) - 1)]


def _merge_continuation_rows(grid: list[list[str]],
                             row_spans: list[tuple[float, float]],
                             med_h: float) -> list[list[str]]:
    """Merge wrapped multi-line rows in borderless tables.

    Handles:
      1. 2-column Key: Value spec lists with wrapped keys (both bottom-aligned
         values like ["Min. Nosebar", ""] + ["Diameter:", "6 mm"] and
         top-aligned values like ["Min. Nosebar", "6 mm"] + ["Diameter:", ""])
         or wrapped values (["Surface:", "Close,"] + ["", "Smooth Surface"]).
      2. General N-column borderless tables where a sparse continuation row
         sits strictly closer to its parent row than the table's normal row
         spacing.
    """
    if len(grid) < 2:
        return grid
    ncols = len(grid[0])
    gaps = [max(0.0, row_spans[i + 1][0] - row_spans[i][1])
            for i in range(len(row_spans) - 1)]
    pos_gaps = sorted(g for g in gaps if g > 0.5)
    med_gap = pos_gaps[len(pos_gaps) // 2] if pos_gaps else med_h

    def _join_text(a: str, b: str) -> str:
        if not a:
            return b
        if not b:
            return a
        return f"{a} {b}"

    if ncols == 2:
        col0_nonempty = [r[0].strip() for r in grid if r[0].strip()]
        colon_keyed = (
            bool(col0_nonempty)
            and sum(1 for k in col0_nonempty if k.endswith(":"))
            >= max(2, len(col0_nonempty) * 0.4)
        )
        # Pass 1: merge orphan top-wrapped key lines downward into the row
        # that finishes the key (e.g. ["Min. Nosebar", ""] + ["Diameter:", "6 mm"]).
        merged_g: list[list[str]] = []
        merged_s: list[tuple[float, float]] = []
        i = 0
        while i < len(grid):
            r = list(grid[i])
            sp = row_spans[i]
            while i + 1 < len(grid):
                nxt = grid[i + 1]
                gap = max(0.0, row_spans[i + 1][0] - sp[1])
                top_key_wrap = (
                    bool(r[0].strip()) and not r[1].strip()
                    and not r[0].strip().endswith(":")
                    and bool(nxt[0].strip())
                    and gap <= 1.25 * med_h
                    and (
                        (colon_keyed and (nxt[0].strip().endswith(":")
                                          or not nxt[1].strip()))
                        or (not colon_keyed and bool(nxt[1].strip())
                            and gap < 0.72 * med_gap)
                    )
                )
                if not top_key_wrap:
                    break
                r = [_join_text(r[0], nxt[0]), nxt[1]]
                sp = (sp[0], max(sp[1], row_spans[i + 1][1]))
                i += 1
            merged_g.append(r)
            merged_s.append(sp)
            i += 1

        # Pass 2: merge bottom-wrapped values (["", "cont"]) or top-aligned
        # bottom-wrapped keys (["Diameter:", ""]) upward into the previous row.
        out: list[list[str]] = []
        out_s: list[tuple[float, float]] = []
        for r, sp in zip(merged_g, merged_s):
            if out:
                prev = out[-1]
                gap = max(0.0, sp[0] - out_s[-1][1])
                val_wrap = (
                    not r[0].strip() and bool(r[1].strip())
                    and bool(prev[0].strip()) and bool(prev[1].strip())
                    and gap <= 1.25 * med_h
                )
                bot_key_wrap = (
                    colon_keyed
                    and bool(r[0].strip()) and r[0].strip().endswith(":")
                    and not r[1].strip()
                    and bool(prev[0].strip()) and not prev[0].strip().endswith(":")
                    and bool(prev[1].strip())
                    and gap <= 1.25 * med_h
                )
                if val_wrap:
                    prev[1] = _join_text(prev[1], r[1])
                    out_s[-1] = (out_s[-1][0], max(out_s[-1][1], sp[1]))
                    continue
                if bot_key_wrap:
                    prev[0] = _join_text(prev[0], r[0])
                    out_s[-1] = (out_s[-1][0], max(out_s[-1][1], sp[1]))
                    continue
            out.append(list(r))
            out_s.append(sp)
        return out

    # General N-column borderless table (ncols >= 3): merge a sparse
    # continuation row upward only when its gap is strictly tighter than the
    # table's median inter-row rhythm.
    out = []
    out_s = []
    for r, sp in zip(grid, row_spans):
        filled = [c for c in range(ncols) if r[c].strip()]
        if out and 0 < len(filled) < max(2, ncols / 2):
            prev = out[-1]
            prev_filled = sum(1 for c in prev if c.strip())
            gap = max(0.0, sp[0] - out_s[-1][1])
            if prev_filled >= 2 and gap <= 0.9 * med_h and gap < 0.72 * med_gap:
                for c in filled:
                    prev[c] = _join_text(prev[c], r[c])
                out_s[-1] = (out_s[-1][0], max(out_s[-1][1], sp[1]))
                continue
        out.append(list(r))
        out_s.append(sp)
    return out


def _cluster_boxes(boxes: list,
                   row_bands: list[tuple[float, float]] | None = None) -> list:
    """Reconstruct a grid from OCR line boxes (borderless or horizontal-only
    tables).

    Rows: assigned to explicit visual `row_bands` when detected by OpenCV,
    otherwise clustered by vertical overlap / center proximity.
    Columns: SPARTAN vertical whitespace projection (alignment-agnostic).
    """
    if not boxes:
        return []
    heights = sorted(max(1.0, b[3] - b[1]) for b in boxes)
    med_h = heights[len(heights) // 2]

    if row_bands:
        band_groups: list[list] = [[] for _ in row_bands]
        for box in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
            cy = (box[1] + box[3]) / 2
            best_idx = None
            for idx, (ry0, ry1) in enumerate(row_bands):
                if ry0 <= cy <= ry1:
                    best_idx = idx
                    break
            if best_idx is None:
                best_idx = min(
                    range(len(row_bands)),
                    key=lambda idx: abs(cy - (row_bands[idx][0] + row_bands[idx][1]) / 2),
                )
            band_groups[best_idx].append(box)
        rows = [((row_bands[i][0] + row_bands[i][1]) / 2, grp)
                for i, grp in enumerate(band_groups) if grp]
    else:
        rows = []
        for box in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
            cy = (box[1] + box[3]) / 2
            bh = max(1.0, box[3] - box[1])
            placed = False
            if rows:
                prev_cy, group = rows[-1]
                gy0 = min(b[1] for b in group)
                gy1 = max(b[3] for b in group)
                overlap = min(gy1, box[3]) - max(gy0, box[1])
                if (abs(cy - prev_cy) <= 0.55 * med_h
                        or overlap > 0.35 * min(bh, max(1.0, gy1 - gy0))):
                    group.append(box)
                    rows[-1] = (sum((b[1] + b[3]) / 2 for b in group) / len(group), group)
                    placed = True
            if not placed:
                rows.append((cy, [box]))

    col_bounds = _whitespace_column_bounds(boxes, med_h)
    ncols = len(col_bounds)
    if ncols == 0:
        return []

    grid = []
    row_spans: list[tuple[float, float]] = []
    for _cy, group in rows:
        cells: list[list[tuple[float, float, float, float, str]]] = [
            [] for _ in range(ncols)
        ]
        for box in sorted(group, key=lambda b: (b[0], b[1])):
            bx0, _by0, bx1, _by1, _text = box
            # Assign box to the column with the largest horizontal overlap;
            # tie-break by nearest column center.
            best_c = 0
            best_ov = -1.0
            for ci, (cx0, cx1) in enumerate(col_bounds):
                ov = min(bx1, cx1) - max(bx0, cx0)
                if ov > best_ov:
                    best_ov = ov
                    best_c = ci
            if best_ov <= 0:
                bcx = (bx0 + bx1) / 2.0
                best_c = min(range(ncols),
                             key=lambda ci: abs(bcx - (col_bounds[ci][0] + col_bounds[ci][1]) / 2.0))
            cells[best_c].append(box)
        row_cells = []
        for cboxes in cells:
            if not cboxes:
                row_cells.append("")
            else:
                lines = []
                for _lx0, _ly0, _lx1, _ly1, members in ocr._line_group(cboxes):
                    lt = " ".join(m[4] for m in members).strip()
                    if lt:
                        lines.append(lt)
                row_cells.append(_clean_cell_text("\n".join(lines)))
        grid.append(row_cells)
        row_spans.append((min(b[1] for b in group), max(b[3] for b in group)))

    # Single-column key/value lists where label and value merged into one
    # detection: split at the first colon.
    if grid and all(len(r) == 1 for r in grid) \
            and sum(1 for r in grid if ":" in r[0]) >= len(grid) / 2:
        grid = [[r[0].split(":", 1)[0] + ":", r[0].split(":", 1)[1].strip()]
                if ":" in r[0] else [r[0], ""] for r in grid]

    if not row_bands:
        grid = _merge_continuation_rows(grid, row_spans, med_h)
    return grid


def _extract_table_hybrid(pdf_path: str, page_no: int, rect: list,
                          ocr_engine: str = "auto", dpi: int = 300):
    import pdfplumber

    info = _new_info("hybrid")
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_no]
        px0, ptop, px1, pbottom = page.bbox
        x0 = max(rect[0] + px0, px0)
        top = max(rect[1] + ptop, ptop)
        x1 = min(rect[2] + px0, px1)
        bottom = min(rect[3] + ptop, pbottom)
        if x1 - x0 < 2 or bottom - top < 2:
            return None, _finish(info)
        region = page.crop((x0, top, x1, bottom))

        found = _best_table(region.find_tables())
        if found is None:
            found = _best_table(region.find_tables(_FALLBACK_SETTINGS))
        if found is None:
            if ocr_engine != "text-only":
                return _extract_table_ocr(pdf_path, page_no, rect,
                                          ocr_engine, dpi)
            return None, _finish(info)
        table, data = found
        ncols = max((len(row) for row in data), default=0)
        data = [list(row) + [None] * (ncols - len(row)) for row in data]
        bboxes = [list(row.cells) for row in table.rows]

        # Font forensics over the whole page: big samples give the vowel /
        # symbol statistics enough signal even when a single cell is short.
        samples: dict = {}
        for ch in page.chars:
            samples.setdefault(ch.get("fontname") or "?", []).append(
                ch.get("text") or "")
        broken = {name for name, chs in samples.items()
                  if _font_broken("".join(chs))}
        info["broken_fonts"] = sorted(broken)

        suspect = set()
        if broken:
            for ch in region.chars:
                if (ch.get("fontname") or "?") not in broken:
                    continue
                cx = (ch["x0"] + ch["x1"]) / 2
                cy = (ch["top"] + ch["bottom"]) / 2
                for r, row in enumerate(bboxes):
                    for c, bb in enumerate(row or []):
                        if bb and bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3]:
                            suspect.add((r, c))

    text_garbled = {(r, c) for r, row in enumerate(data)
                    for c, cell in enumerate(row)
                    if cell and ocr.looks_garbled(str(cell))}
    info["garbled_cells"] = len(text_garbled)
    info["suspect_cells"] = len(suspect)

    targets = text_garbled | suspect
    if broken:
        # A dropped-character cell reads as empty; when the page has a broken
        # font, "empty" is not to be believed - check the pixels.
        targets |= {(r, c) for r, row in enumerate(data)
                    for c in range(ncols) if not (row[c] or "").strip()}
    if targets:
        _reread_cells(pdf_path, page_no, data, bboxes, (px0, ptop),
                      targets, text_garbled - suspect, ncols,
                      ocr_engine, dpi, info)

    rows = normalize(data)
    rows = [r for r in rows if any(c.strip() for c in r)]
    if rows:
        keep = [i for i in range(len(rows[0]))
                if any(r[i].strip() for r in rows)]
        rows = [[r[i] for i in keep] for r in rows]
    return (rows or None), _finish(info)


def _finish(info: dict) -> dict:
    info["engines"] = sorted(info["engines"])
    return info
