"""Table extraction inside an annotated rectangle, via pdfplumber.

Tries the default lines-based detection first (works for ruled tables like
the "Technical Information" blocks), then falls back to text-alignment
detection for borderless spec lists.

Broken embedded fonts are handled by *font forensics* rather than by
trusting cell text: fonts without a usable ToUnicode map corrupt cells in
ways plain text heuristics cannot catch - "(cid:53)..." placeholders,
shifted alphabets (",_JLSSLU[" for "Excellent"), silently dropped
characters ("Pitch:" losing its value), or scrambled interleaving
("BI lue hite Gray"). Each font is judged on its aggregate text across the
whole page (a large, statistically reliable sample); any cell containing a
character from a broken font - and any empty cell, when broken fonts are
present - is re-read by OCR-ing just that cell's raster. Cells set purely
in healthy fonts keep their exact text-layer content.
"""

from __future__ import annotations

from ..mapping import normalize
from ..pdfcompat import fitz
from . import ocr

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


def _cell_bbox(bboxes: list, r: int, c: int):
    """Cell bbox, reconstructed from the row/column extents when pdfplumber
    reports None (merged or empty cells)."""
    row = bboxes[r] if r < len(bboxes) else None
    bb = row[c] if row and c < len(row) else None
    if bb:
        return bb
    col = [rw[c] for rw in bboxes if rw and c < len(rw) and rw[c]]
    ys = [b for b in (row or []) if b]
    if not col or not ys:
        return None
    return (min(b[0] for b in col), min(b[1] for b in ys),
            max(b[2] for b in col), max(b[3] for b in ys))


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
                new = " ".join(result["text"].split())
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
        # Only vector ruling lines are trusted for geometry; text-alignment
        # grids inherit the text layer's phantom rows, so they are not used.
        found = _best_table(region.find_tables())
        bboxes = [list(row.cells) for row in found[0].rows] if found else None

    doc = fitz.open(pdf_path)
    try:
        engine = "auto" if ocr_engine == "auto" else ocr_engine
        # Whole-table pass at >=600 DPI. The detector downscales to
        # max_side_len regardless, but recognition crops from the full-
        # resolution render - measured to be where word spacing is won or
        # lost, at negligible extra cost.
        res = ocr.raster_ocr_boxes(doc, page_no, rect, engine=engine,
                                   dpi=max(dpi, 600))
    finally:
        doc.close()
    if res is None:
        info["ocr_missing"] = True
        return None, _finish(info)
    info["engines"].add(res["engine"])
    boxes = res["boxes"]
    if not boxes:
        return None, _finish(info)

    if bboxes:
        data = _boxes_into_cells(boxes, bboxes, (px0, ptop))
    else:
        data = _cluster_boxes(boxes)
    rows = normalize(data)
    rows = [r for r in rows if any(c.strip() for c in r)]
    if rows:
        keep = [i for i in range(len(rows[0]))
                if any(r[i].strip() for r in rows)]
        rows = [[r[i] for i in keep] for r in rows]
    return (rows or None), _finish(info)


def _boxes_into_cells(boxes: list, bboxes: list, offset: tuple) -> list:
    """Distribute OCR line boxes into a ruled grid by center point."""
    px0, ptop = offset
    nrows = len(bboxes)
    ncols = max((len(r) for r in bboxes), default=0)
    grid = [[[] for _ in range(ncols)] for _ in range(nrows)]
    for bx0, by0, bx1, by1, text in boxes:
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        for r in range(nrows):
            for c in range(ncols):
                bb = _cell_bbox(bboxes, r, c)
                if bb and (bb[0] - px0 <= cx <= bb[2] - px0
                           and bb[1] - ptop <= cy <= bb[3] - ptop):
                    grid[r][c].append((by0, bx0, text))
                    break
            else:
                continue
            break
    return [[" ".join(t for _, _, t in sorted(cell)) for cell in row]
            for row in grid]


def _cluster_boxes(boxes: list) -> list:
    """Reconstruct a grid from OCR line boxes alone (borderless spec lists).
    Rows: cluster by vertical center. Columns: cluster by left edge."""
    med_h = sorted(b[3] - b[1] for b in boxes)[len(boxes) // 2]

    rows: list = []
    for box in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        cy = (box[1] + box[3]) / 2
        if rows and abs(cy - rows[-1][0]) <= 0.6 * med_h:
            group = rows[-1][1]
            group.append(box)
            rows[-1] = (sum((b[1] + b[3]) / 2 for b in group) / len(group), group)
        else:
            rows.append((cy, [box]))

    col_starts: list = []
    for box in sorted(boxes, key=lambda b: b[0]):
        if col_starts and box[0] - col_starts[-1] <= max(10.0, med_h):
            continue
        col_starts.append(box[0])

    grid = []
    for _cy, group in rows:
        cells: list = [[] for _ in col_starts]
        for box in sorted(group, key=lambda b: b[0]):
            idx = max(i for i, cs in enumerate(col_starts)
                      if box[0] >= cs - max(10.0, med_h))
            cells[idx].append(box[4])
        grid.append([" ".join(c) for c in cells])

    # Single-column key/value lists where label and value merged into one
    # detection: split at the first colon.
    if grid and all(len(r) == 1 for r in grid) \
            and sum(1 for r in grid if ":" in r[0]) >= len(grid) / 2:
        grid = [[r[0].split(":", 1)[0] + ":", r[0].split(":", 1)[1].strip()]
                if ":" in r[0] else [r[0], ""] for r in grid]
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
