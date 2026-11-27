"""Automated page layout analysis: detect tables, images, drawings and text.

Inspired by SPARTAN (OpenCV morphological heuristics, outer-frame filtering,
boundary & text-region segmentation, and column whitespace analysis) combined
with PyMuPDF / pdfplumber vector inspection when available.

Runs completely offline on CPU with zero model training or extra dependencies,
producing draft `DetectedRegion` proposals in PDF point coordinates that the
UI can turn into editable annotations with one click.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from ..pdfcompat import fitz
from ..schema import ROLE_MAP
from . import ocr
from .tables import _cluster_1d, _whitespace_column_bounds


@dataclass
class DetectedRegion:
    """One auto-detected candidate object on a PDF page."""

    rect: list[float]          # [x0, y0, x1, y1] in PDF points
    role: str                  # key in schema.ROLE_MAP
    confidence: float = 0.8    # 0.0 - 1.0 heuristic score
    source: str = ""           # detector that produced it
    summary: str = ""          # short human-readable description


# Common industrial-catalog feature keywords that identify 2-col spec tables.
_SPEC_KEYWORDS = (
    "pitch", "surface", "minimum width", "min. width", "open area", "flight",
    "sidewall", "pin", "approved", "color", "colour", "cleanability",
    "nosebar", "thickness", "material", "curve", "application", "collapse",
    "contact area", "divider", "temperature", "belt strength", "belt weight",
    "weight", "width", "diameter",
)

_CERT_RE = re.compile(
    r"\b(?:FDA|EU\s*\d*|USDA|NSF|ISO\s*\d*|HALAL|CE|ATEX|RoHS|UL|Approved|Certif\w*)\b",
    re.IGNORECASE,
)

_BULLET_RE = re.compile(r"^\s*(?:[-–—•▪▸►*✓✔●○]|\d+[.)])\s+")
_CHROME_TEXT_RE = re.compile(
    r"^(?:(?:https?://|www\.)\S+|\d{1,4}|page\s+\d+(?:\s*/\s*\d+)?)$",
    re.IGNORECASE,
)
_SECTION_HDR_RE = re.compile(
    r"(?:\btechnical\s+information\b|\btechnical\s+data\b|\bspecifications?\b"
    r"|\bdimensions?\b|\bimportant\s+notes?\b|\bproduct\s+features\b)$",
    re.IGNORECASE,
)


# ----------------------------------------------------------------- geometry

def rect_area(r: list[float]) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def rect_intersection(a: list[float], b: list[float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def rect_iou(a: list[float], b: list[float]) -> float:
    inter = rect_intersection(a, b)
    if inter <= 0.0:
        return 0.0
    union = rect_area(a) + rect_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def overlap_ratio(a: list[float], b: list[float]) -> float:
    """Intersection divided by the smaller box's area (catches containment)."""
    inter = rect_intersection(a, b)
    if inter <= 0.0:
        return 0.0
    smaller = min(rect_area(a), rect_area(b))
    return inter / smaller if smaller > 0.0 else 0.0


def is_outer_frame(rect: list[float], page_w: float, page_h: float) -> bool:
    """SPARTAN outer-frame rejection: ignore borders/backgrounds covering
    >= 75% of the page area."""
    page_area = max(1.0, page_w * page_h)
    area_frac = rect_area(rect) / page_area
    if area_frac >= 0.75:
        return True
    w_frac = (rect[2] - rect[0]) / max(1.0, page_w)
    h_frac = (rect[3] - rect[1]) / max(1.0, page_h)
    return w_frac >= 0.92 and h_frac >= 0.82


def _is_margin_chrome(rect: list[float], page_w: float, page_h: float,
                      text: str = "") -> bool:
    """Ignore narrow running page headers/footers, URLs, and page numbers."""
    h = rect[3] - rect[1]
    if h <= 28.0 and (rect[3] < 0.045 * page_h or rect[1] > 0.955 * page_h):
        return True
    # Running footer URLs / page numbers sit in the bottom ~10% band.
    if text and h <= 36.0 and (rect[1] > 0.89 * page_h or rect[3] < 0.08 * page_h):
        tokens = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if tokens and all(_CHROME_TEXT_RE.match(t) for t in tokens):
            return True
    return False


def _normalize_chrome_text(text: str) -> str:
    """Normalize text for cross-page chrome comparison (strip digits so
    'Page 23' and 'Page 24' match, while 'MP80 NP' and 'SM127 FG' differ)."""
    cleaned = re.sub(r"\d+", "#", (text or "").strip().lower())
    return " ".join(cleaned.split())


def _detect_repeated_chrome(doc, page_no: int, page_w: float,
                            page_h: float,
                            edge_cache: dict | None = None) -> list[list[float]]:
    """Detect repeated supplier logos, running headers, and page footers by
    comparing edge elements against neighboring pages in the same catalog.

    Unlike naive bbox-only matching (which falsely rejects template-aligned
    product titles and spec rows that sit at the same coordinates on every
    page), this requires *identical content*:
      - text blocks: identical normalized text string (ignoring page numbers)
      - embedded images: same image xref or same compact corner-logo size
      - vector logos: compact top/bottom corner clusters (< 110pt tall)
    """
    if doc is None or getattr(doc, "page_count", 0) < 2:
        return []

    neighbors = [
        p for p in (page_no - 2, page_no - 1, page_no + 1, page_no + 2)
        if 0 <= p < doc.page_count
    ]
    if not neighbors:
        return []

    def _edge_items(pno: int) -> list[tuple[str, list[float], str]]:
        """Returns [(kind, rect, signature), ...] near top/bottom page edges."""
        if edge_cache is not None and pno in edge_cache:
            return edge_cache[pno]
        pg = doc[pno]
        pw, ph = float(pg.rect.width), float(pg.rect.height)
        items: list[tuple[str, list[float], str]] = []

        def _is_edge(r: list[float]) -> bool:
            if is_outer_frame(r, pw, ph):
                return False
            # Top 13% (header/logo strip) or bottom 10% (footer/URL/page-no strip)
            return r[3] <= 0.13 * ph or r[1] >= 0.90 * ph

        try:
            for info in pg.get_images(full=True):
                xref = info[0]
                for rr in pg.get_image_rects(xref):
                    r = [float(rr.x0), float(rr.y0), float(rr.x1), float(rr.y1)]
                    if _is_edge(r):
                        sig = f"{xref}:{int(r[2] - r[0])}x{int(r[3] - r[1])}"
                        items.append(("img", r, sig))
        except Exception:
            pass
        try:
            vec_edge = []
            for d in pg.get_drawings():
                rr = d.get("rect")
                if rr is None:
                    continue
                r = [float(rr.x0), float(rr.y0), float(rr.x1), float(rr.y1)]
                if _is_edge(r) and rect_area(r) >= 4.0:
                    vec_edge.append(r)
            for mr in _merge_rects(vec_edge, gap=5.0):
                if _is_edge(mr) and (mr[3] - mr[1]) <= 95.0:
                    sig = f"{int(mr[2] - mr[0])}x{int(mr[3] - mr[1])}"
                    items.append(("vec", mr, sig))
        except Exception:
            pass
        try:
            for blk in pg.get_text("dict").get("blocks", []):
                if blk.get("type", 0) != 0:
                    continue
                bb = blk.get("bbox")
                if not bb:
                    continue
                r = [float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])]
                if not _is_edge(r):
                    continue
                txt = " ".join(
                    s.get("text", "")
                    for ln in blk.get("lines", [])
                    for s in ln.get("spans", [])
                ).strip()
                sig = _normalize_chrome_text(txt)
                if sig:
                    items.append(("txt", r, sig))
        except Exception:
            pass
        if edge_cache is not None:
            edge_cache[pno] = items
        return items

    cur_items = _edge_items(page_no)
    if not cur_items:
        return []
    neighbor_sets = [_edge_items(p) for p in neighbors]
    min_hits = 2 if len(neighbors) >= 2 else 1

    chrome: list[list[float]] = []
    for kind, r, sig in cur_items:
        hits = sum(
            1 for nset in neighbor_sets
            if any(nk == kind and nsig == sig and rect_iou(r, nr) > 0.72
                   for nk, nr, nsig in nset)
        )
        if hits >= min_hits:
            chrome.append(_pad_rect(r, page_w, page_h, pad=2.0))
    return _merge_rects(chrome, gap=2.0)


def _pad_rect(rect: list[float], page_w: float, page_h: float,
              pad: float = 3.0) -> list[float]:
    return [
        max(0.0, float(rect[0]) - pad),
        max(0.0, float(rect[1]) - pad),
        min(page_w, float(rect[2]) + pad),
        min(page_h, float(rect[3]) + pad),
    ]


def _merge_rects(rects: list[list[float]], gap: float = 8.0) -> list[list[float]]:
    """Cluster rects whose expanded boxes intersect (union-find)."""
    if not rects:
        return []
    n = len(rects)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        ax0, ay0, ax1, ay1 = rects[i]
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = rects[j]
            if (ax0 - gap <= bx1 and bx0 - gap <= ax1
                    and ay0 - gap <= by1 and by0 - gap <= ay1):
                union(i, j)

    groups: dict[int, list[list[float]]] = {}
    for i, r in enumerate(rects):
        groups.setdefault(find(i), []).append(r)

    merged = []
    for grp in groups.values():
        merged.append([
            min(r[0] for r in grp),
            min(r[1] for r in grp),
            max(r[2] for r in grp),
            max(r[3] for r in grp),
        ])
    return merged


# ----------------------------------------------------------- visual helpers

def _render_page_rgb(page, dpi: int = 150) -> np.ndarray:
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return arr[:, :, :3].copy()


def _crop_rgb(page_arr: np.ndarray | None, rect: list[float],
              dpi: int = 150) -> np.ndarray | None:
    if page_arr is None:
        return None
    zoom = dpi / 72.0
    h, w = page_arr.shape[:2]
    x0 = max(0, int(rect[0] * zoom))
    y0 = max(0, int(rect[1] * zoom))
    x1 = min(w, int(rect[2] * zoom))
    y1 = min(h, int(rect[3] * zoom))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return page_arr[y0:y1, x0:x1]


def classify_visual_role(patch: np.ndarray | None,
                         is_vector_cluster: bool = False) -> str:
    """Distinguish a product photo from a technical/CAD drawing.

    Line-art drawings are predominantly white background with low color
    saturation; product photos or shaded renders have denser tone/color.
    """
    if patch is None or patch.size == 0:
        return "technical_drawing" if is_vector_cluster else "product_image"
    rgb = patch.astype(np.float32)
    gray = rgb.mean(axis=2)
    non_white = gray < 238.0
    white_ratio = 1.0 - float(non_white.mean())

    if non_white.any():
        nw_rgb = rgb[non_white]
        chroma = (nw_rgb.max(axis=1) - nw_rgb.min(axis=1)).mean()
        tone_std = float(gray[non_white].std())
    else:
        chroma = 0.0
        tone_std = 0.0

    # High color chroma (> 26) means a colored photo/3D render even when a
    # diagonal product sits on a white background; CAD technical drawings are
    # monochrome line art (chroma < 16).
    if chroma > 26.0:
        return "product_image"

    if is_vector_cluster:
        return "technical_drawing"

    # Embedded raster: mostly white + nearly monochrome = technical drawing.
    if white_ratio > 0.65 and chroma < 14.0 and tone_std < 55.0:
        return "technical_drawing"
    return "product_image"


_STRONG_SPEC_KEYWORDS = (
    "belt material", "pin material", "rubber material", "belt strength",
    "belt weight", "belt surface", "minimum width", "open area",
    "cleanability", "nosebar",
)
_STRONG_DIM_KEYWORDS = (
    "belt width", "belth width", "belthwidth", "number of teeth",
    "pitch diameter", "bore", "sprocket", "indent",
)


def _classify_table_role(ncols: int, nrows: int, text: str = "") -> str:
    """Pick spec_table (product features) vs dimension_table (per-SKU parts)."""
    low = (text or "").lower()
    if any(dw in low for dw in _STRONG_DIM_KEYWORDS):
        return "dimension_table"
    if ncols <= 2:
        return "spec_table"
    # Material/property comparison tables ("Belt Material / Belt Strength /
    # Temperature / Belt Weight") are product-level spec tables even when a
    # belt series offers 5-8 material variants across columns.
    if any(sw in low for sw in _STRONG_SPEC_KEYWORDS) and nrows <= 12:
        return "spec_table"
    kw_hits = sum(1 for kw in _SPEC_KEYWORDS if kw in low)
    if kw_hits >= 2 and ncols <= 6 and nrows <= 10:
        return "spec_table"
    return "dimension_table"


# --------------------------------------------------------- stage A: tables

def detect_opencv_tables(page_arr: np.ndarray, page_w: float, page_h: float,
                         dpi: int = 150) -> list[DetectedRegion]:
    """SPARTAN OpenCV morphological table region detector.

    Finds:
      1. Grid/bordered tables via H+V morphological line masks and junction counts.
      2. Horizontal-rule-only ("booktabs") tables via stacks of >=3 aligned
         parallel horizontal rules.
    Outer page frames (>=75% of page) are automatically ignored.
    """
    try:
        import cv2
    except Exception:
        return []
    if page_arr is None or page_arr.size == 0:
        return []

    h, w = page_arr.shape[:2]
    zoom = dpi / 72.0
    gray = cv2.cvtColor(page_arr, cv2.COLOR_RGB2GRAY) if page_arr.ndim == 3 else page_arr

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

    hk_len = max(24, int(w * 0.045))
    vk_len = max(18, int(h * 0.028))
    h_mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk_len, 1)))
    v_mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_len)))

    h_dil = cv2.dilate(h_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    v_dil = cv2.dilate(v_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
    grid_mask = cv2.bitwise_or(h_dil, v_dil)
    joints = cv2.bitwise_and(h_dil, v_dil)

    results: list[DetectedRegion] = []
    contours, _ = cv2.findContours(grid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        rect = [x / zoom, y / zoom, (x + cw) / zoom, (y + ch) / zoom]
        if (rect[2] - rect[0] < 60.0 or rect[3] - rect[1] < 24.0
                or is_outer_frame(rect, page_w, page_h)):
            continue
        # Count distinct line intersections inside the contour: a plain hollow
        # box framing an image has only 4 corners; a real table has >= 6
        # junctions (at least 1 interior divider) or >= 2 interior lines.
        roi_j = joints[y:y + ch, x:x + cw]
        nj, _ = cv2.connectedComponents(roi_j)
        num_joints = nj - 1
        if num_joints < 6:
            continue

        # Estimate row/col counts from projections inside the candidate ROI.
        roi_h = h_mask[y:y + ch, x:x + cw]
        roi_v = v_mask[y:y + ch, x:x + cw]
        h_ys = _cluster_1d(
            [ry for ry in range(ch) if int(roi_h[ry].sum()) >= 255 * cw * 0.25],
            max(4.0, ch * 0.015),
        )
        v_xs = _cluster_1d(
            [rx for rx in range(cw) if int(roi_v[:, rx].sum()) >= 255 * ch * 0.20],
            max(4.0, cw * 0.015),
        )
        nrows = max(1, len(h_ys) - 1)
        ncols = max(1, len(v_xs) - 1)
        if nrows < 2 and ncols < 2:
            continue
        padded = _pad_rect(rect, page_w, page_h, pad=3.0)
        role = _classify_table_role(ncols, nrows)
        results.append(DetectedRegion(
            rect=padded,
            role=role,
            confidence=0.88,
            source="opencv-grid",
            summary=f"~{nrows}×{ncols} ruled table",
        ))

    # Horizontal-rules-only tables: >= 3 stacked parallel horizontal rules with
    # similar left/right x-alignment not already covered by a grid table.
    num_l, _lbl, stats, _cen = cv2.connectedComponentsWithStats(h_mask)
    segs = []
    min_rule_w = max(40, int(w * 0.14))
    for i in range(1, num_l):
        sx = stats[i, cv2.CC_STAT_LEFT]
        sy = stats[i, cv2.CC_STAT_TOP]
        sw = stats[i, cv2.CC_STAT_WIDTH]
        sh = stats[i, cv2.CC_STAT_HEIGHT]
        if sw >= min_rule_w and sh <= max(8, int(h * 0.015)):
            segs.append((sx / zoom, sy / zoom, (sx + sw) / zoom, (sy + sh) / zoom))

    segs.sort(key=lambda s: s[1])
    used = [False] * len(segs)
    for i, s in enumerate(segs):
        if used[i]:
            continue
        stack = [s]
        used[i] = True
        for j in range(i + 1, len(segs)):
            if used[j]:
                continue
            t = segs[j]
            last = stack[-1]
            # Similar horizontal alignment & reasonable single-row gap (<= 34pt;
            # wider gaps indicate a separate table below).
            if (t[1] - last[3] <= 34.0
                    and abs(t[0] - last[0]) <= 18.0
                    and abs(t[2] - last[2]) <= 18.0):
                stack.append(t)
                used[j] = True
        if len(stack) >= 3:
            rect = [
                min(k[0] for k in stack),
                max(0.0, stack[0][1] - 14.0),  # include top header row above 1st rule
                max(k[2] for k in stack),
                min(page_h, stack[-1][3] + 14.0),
            ]
            if (not is_outer_frame(rect, page_w, page_h)
                    and not any(overlap_ratio(rect, r.rect) > 0.45 for r in results)):
                results.append(DetectedRegion(
                    rect=_pad_rect(rect, page_w, page_h, pad=3.0),
                    role="spec_table",
                    confidence=0.76,
                    source="opencv-rules",
                    summary=f"~{len(stack)} horizontal-rule table",
                ))

    return results


def detect_whitespace_tables(
    text_spans: list[tuple[float, float, float, float, str]],
    blocked_rects: list[list[float]],
    page_w: float,
    page_h: float,
) -> list[DetectedRegion]:
    """SPARTAN column whitespace analysis for borderless tables & spec lists.

    Takes `(x0, y0, x1, y1, text)` spans (from PyMuPDF or OCR) outside already
    detected ruled tables, clusters vertically contiguous rows, and checks
    whether vertical whitespace projection finds >= 2 consistent columns or
    a `Key: Value` spec list.
    """
    free = []
    for sp in text_spans:
        x0, y0, x1, y1, txt = sp
        s_txt = txt.strip()
        if not s_txt:
            continue
        # Bullet-prefixed marketing/notes lines ("- Standard belt increments...")
        # are prose/feature lists, never cells of a borderless table (prevents
        # two side-by-side bullet lists from merging into a fake 2-col table!).
        if _BULLET_RE.match(s_txt):
            continue
        r = [x0, y0, x1, y1]
        if _is_margin_chrome(r, page_w, page_h):
            continue
        if any(overlap_ratio(r, b) > 0.35 for b in blocked_rects):
            continue
        free.append(sp)
    if len(free) < 3:
        return []

    heights = sorted(max(2.0, s[3] - s[1]) for s in free)
    med_h = heights[len(heights) // 2]

    # Group spans into visual lines first.
    lines: list[dict] = []
    for sp in sorted(free, key=lambda s: ((s[1] + s[3]) / 2.0, s[0])):
        cy = (sp[1] + sp[3]) / 2.0
        bh = max(1.0, sp[3] - sp[1])
        placed = False
        for ln in reversed(lines):
            if cy - ln["cy"] > med_h * 1.6:
                break
            ov = min(ln["y1"], sp[3]) - max(ln["y0"], sp[1])
            if abs(cy - ln["cy"]) <= 0.5 * med_h or ov > 0.35 * min(bh, ln["y1"] - ln["y0"]):
                ln["spans"].append(sp)
                ln["x0"] = min(ln["x0"], sp[0])
                ln["y0"] = min(ln["y0"], sp[1])
                ln["x1"] = max(ln["x1"], sp[2])
                ln["y1"] = max(ln["y1"], sp[3])
                ln["cy"] = sum((k[1] + k[3]) / 2.0 for k in ln["spans"]) / len(ln["spans"])
                placed = True
                break
        if not placed:
            lines.append({
                "x0": sp[0], "y0": sp[1], "x1": sp[2], "y1": sp[3],
                "cy": cy, "spans": [sp],
            })

    # Cluster vertically contiguous lines into candidate blocks (also require
    # horizontal overlap AND compatible line height so a big page Title like
    # "MP80 NP" never merges into a small-font spec table underneath it).
    blocks: list[list[dict]] = []
    for ln in sorted(lines, key=lambda l: (l["y0"], l["x0"])):
        lh = max(2.0, ln["y1"] - ln["y0"])
        best_blk = None
        best_gap = 1e9
        for blk in blocks:
            last = blk[-1]
            blk_hs = sorted(max(2.0, k["y1"] - k["y0"]) for k in blk)
            blk_h = blk_hs[len(blk_hs) // 2]
            if lh >= 1.40 * blk_h or blk_h >= 1.40 * lh:
                continue
            vgap = ln["y0"] - last["y1"]
            if -blk_h <= vgap <= max(13.0, blk_h * 1.65):
                bx0 = min(k["x0"] for k in blk)
                bx1 = max(k["x1"] for k in blk)
                # Horizontal overlap or close proximity within the same band.
                if ln["x0"] <= bx1 + 40.0 and bx0 <= ln["x1"] + 40.0:
                    if vgap < best_gap:
                        best_gap = vgap
                        best_blk = blk
        if best_blk is not None:
            best_blk.append(ln)
        else:
            blocks.append([ln])

    results: list[DetectedRegion] = []
    for blk in blocks:
        if len(blk) < 3:
            continue
        blk_spans = [sp for ln in blk for sp in ln["spans"]]
        blk_hs = sorted(max(2.0, s[3] - s[1]) for s in blk_spans)
        blk_med_h = blk_hs[len(blk_hs) // 2]

        # Check 1: SPARTAN vertical whitespace projection -> >= 2 aligned cols.
        cols = _whitespace_column_bounds(blk_spans, blk_med_h,
                                         min_gap=max(6.0, 0.7 * blk_med_h))
        if len(cols) >= 2:
            def _row_cols(ln_obj) -> set[int]:
                hits = set()
                for bx0, _by0, bx1, _by1, _txt in ln_obj["spans"]:
                    bcx = (bx0 + bx1) / 2.0
                    for ci, (cx0, cx1) in enumerate(cols):
                        if cx0 <= bcx <= cx1:
                            hits.add(ci)
                            break
                return hits

            # Trim leading/trailing single-column heading lines (e.g. a title
            # or table caption directly above the first spec row).
            trimmed = list(blk)
            while len(trimmed) >= 3 and len(_row_cols(trimmed[0])) < 2:
                txt0 = " ".join(s[4] for s in trimmed[0]["spans"])
                if ":" in txt0:
                    break
                trimmed.pop(0)
            while len(trimmed) >= 3 and len(_row_cols(trimmed[-1])) < 2:
                txt_last = " ".join(s[4] for s in trimmed[-1]["spans"])
                if ":" in txt_last:
                    break
                trimmed.pop()

            rect = [
                min(ln["x0"] for ln in trimmed),
                min(ln["y0"] for ln in trimmed),
                max(ln["x1"] for ln in trimmed),
                max(ln["y1"] for ln in trimmed),
            ]
            if is_outer_frame(rect, page_w, page_h) or rect[2] - rect[0] < 70.0:
                continue

            multi_col_rows = 0
            max_cell_chars = 0
            for ln in trimmed:
                if len(_row_cols(ln)) >= 2:
                    multi_col_rows += 1
                for _bx0, _by0, _bx1, _by1, txt in ln["spans"]:
                    max_cell_chars = max(max_cell_chars, len(txt.strip()))
            # Reject 2-column prose paragraphs (very long sentences per cell).
            if (multi_col_rows >= 3
                    and multi_col_rows / len(trimmed) >= 0.60
                    and max_cell_chars <= 70):
                t_spans = [sp for ln in trimmed for sp in ln["spans"]]
                full_text = " ".join(s[4] for s in t_spans)
                role = _classify_table_role(len(cols), len(trimmed), full_text)
                results.append(DetectedRegion(
                    rect=_pad_rect(rect, page_w, page_h, pad=4.0),
                    role=role,
                    confidence=0.78,
                    source="whitespace-table",
                    summary=f"{len(trimmed)}×{len(cols)} borderless table",
                ))
                continue

        # Check 2: Single-span `Key: Value` spec list (>= 3 concise colon rows).
        trimmed_kv = list(blk)
        while len(trimmed_kv) >= 3 and ":" not in " ".join(s[4] for s in trimmed_kv[0]["spans"]):
            trimmed_kv.pop(0)
        rect = [
            min(ln["x0"] for ln in trimmed_kv),
            min(ln["y0"] for ln in trimmed_kv),
            max(ln["x1"] for ln in trimmed_kv),
            max(ln["y1"] for ln in trimmed_kv),
        ]
        if is_outer_frame(rect, page_w, page_h) or rect[2] - rect[0] < 70.0:
            continue
        line_texts = [" ".join(s[4].strip() for s in sorted(ln["spans"], key=lambda k: k[0]))
                      for ln in trimmed_kv]
        colon_rows = [t for t in line_texts if ":" in t and len(t) <= 90]
        if len(colon_rows) >= 3 and len(colon_rows) / len(trimmed_kv) >= 0.70:
            results.append(DetectedRegion(
                rect=_pad_rect(rect, page_w, page_h, pad=4.0),
                role="spec_table",
                confidence=0.74,
                source="keyvalue-list",
                summary=f"{len(trimmed_kv)}×2 spec list",
            ))

    return results


def _collect_page_text_spans(page) -> list[tuple[float, float, float, float, str]]:
    """Collect word/span boxes from PyMuPDF's text layer for layout analysis."""
    spans: list[tuple[float, float, float, float, str]] = []
    try:
        raw = page.get_text("dict")
    except Exception:
        return spans
    for blk in raw.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", []):
            # Split wide gaps within a PDF line into distinct column spans so
            # borderless tables printed on one line object still show gutters.
            line_spans = [s for s in ln.get("spans", [])
                          if (s.get("text") or "").strip()]
            if not line_spans:
                continue
            cur = None
            for s in sorted(line_spans, key=lambda k: k["bbox"][0]):
                bb = s["bbox"]
                txt = s["text"].strip()
                if cur is None:
                    cur = [bb[0], bb[1], bb[2], bb[3], txt]
                else:
                    h = max(4.0, bb[3] - bb[1])
                    if bb[0] - cur[2] <= max(4.0, 0.55 * h):
                        cur[2] = max(cur[2], bb[2])
                        cur[1] = min(cur[1], bb[1])
                        cur[3] = max(cur[3], bb[3])
                        cur[4] = cur[4] + " " + txt
                    else:
                        spans.append(tuple(cur))
                        cur = [bb[0], bb[1], bb[2], bb[3], txt]
            if cur is not None:
                spans.append(tuple(cur))
    return spans


def _tables_should_merge(a: list[float], b: list[float]) -> bool:
    """True when two ruled-table grid candidates are overlapping or abutting
    halves of the same visual table (e.g. a dark-shaded left label column next
    to a white-ruled right value grid).

    Deliberately does NOT merge two vertically stacked separate tables that
    only barely touch at their padded borders.
    """
    if overlap_ratio(a, b) > 0.15:
        return True
    # Horizontally adjacent with aligned vertical span (left/right table halves)
    h_gap = max(b[0] - a[2], a[0] - b[2])
    v_ov = min(a[3], b[3]) - max(a[1], b[1])
    min_h = max(1.0, min(a[3] - a[1], b[3] - b[1]))
    if -4.0 <= h_gap <= 8.0 and v_ov >= 0.60 * min_h:
        return True
    return False


def merge_table_regions(regions: list[DetectedRegion],
                        page_w: float, page_h: float) -> list[DetectedRegion]:
    """Union any overlapping or abutting partial table detections into single
    coherent table boxes so mixed shaded/unshaded tables never split."""
    if len(regions) <= 1:
        return list(regions)
    n = len(regions)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _tables_should_merge(regions[i].rect, regions[j].rect):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[DetectedRegion]] = {}
    for i, reg in enumerate(regions):
        groups.setdefault(find(i), []).append(reg)

    merged: list[DetectedRegion] = []
    for grp in groups.values():
        if len(grp) == 1:
            merged.append(grp[0])
            continue
        rect = [
            min(r.rect[0] for r in grp),
            min(r.rect[1] for r in grp),
            max(r.rect[2] for r in grp),
            max(r.rect[3] for r in grp),
        ]
        if is_outer_frame(rect, page_w, page_h):
            merged.append(max(grp, key=lambda r: r.confidence))
            continue
        best = max(grp, key=lambda r: r.confidence)
        # Preserve `spec_table` when a vector-table with known cell text
        # classified it as a spec table, otherwise fall back to best/dimension.
        vec_specs = [r for r in grp if r.source == "vector-table" and r.role == "spec_table"]
        if vec_specs:
            role = "spec_table"
        elif any(r.role == "dimension_table" for r in grp):
            role = "dimension_table"
        else:
            role = best.role
        merged.append(DetectedRegion(
            rect=rect,
            role=role,
            confidence=best.confidence,
            source=best.source,
            summary=best.summary,
        ))
    return merged


def _detect_tables(pdf_path: str, page_no: int, page, page_arr: np.ndarray | None,
                   chrome_rects: list[list[float]],
                   page_w: float, page_h: float, dpi: int,
                   plumber_pdf=None,
                   skip_table_patterns: list[str] | None = None) -> list[DetectedRegion]:
    spans = _collect_page_text_spans(page)
    grid_candidates: list[DetectedRegion] = []
    rule_candidates: list[DetectedRegion] = []

    # 1. pdfplumber vector tables (born-digital exact ruling lines).
    def _extract_plumber_tables(pdf_obj) -> None:
        ppage = pdf_obj.pages[page_no]
        px0, ptop, _px1, _pbot = ppage.bbox
        for t in ppage.find_tables() or []:
            bx0, by0, bx1, by1 = t.bbox
            rect = [bx0 - px0, by0 - ptop, bx1 - px0, by1 - ptop]
            if (rect[2] - rect[0] < 45.0 or rect[3] - rect[1] < 20.0
                    or is_outer_frame(rect, page_w, page_h)):
                continue
            if any(overlap_ratio(rect, ch) > 0.50 for ch in chrome_rects):
                continue
            try:
                rows = t.extract() or []
            except Exception:
                rows = []
            nrows = len(rows)
            ncols = max((len(r) for r in rows), default=0)
            if nrows < 2 or ncols < 2:
                continue
            flat = " ".join(str(c or "") for r in rows for c in r)
            role = _classify_table_role(ncols, nrows, flat)
            grid_candidates.append(DetectedRegion(
                rect=_pad_rect(rect, page_w, page_h, pad=3.0),
                role=role,
                confidence=0.95,
                source="vector-table",
                summary=f"{nrows}×{ncols} ruled table",
            ))

    try:
        if plumber_pdf is not None:
            _extract_plumber_tables(plumber_pdf)
        else:
            import pdfplumber
            with pdfplumber.open(pdf_path) as pdf_obj:
                _extract_plumber_tables(pdf_obj)
    except Exception:
        pass

    # 2. SPARTAN OpenCV morphological tables (scanned / raster / horizontal-rule).
    if page_arr is not None:
        for reg in detect_opencv_tables(page_arr, page_w, page_h, dpi=dpi):
            if any(overlap_ratio(reg.rect, ch) > 0.50 for ch in chrome_rects):
                continue
            # On born-digital pages (where the text layer is populated), a real
            # table contains multiple text cells; CAD belt cross-sections and
            # detail callouts have repetitive tooth/dimension lines with only
            # 0-3 short dimension labels ("W", "8") inside.
            if len(spans) >= 5:
                rx0, ry0, rx1, ry1 = reg.rect
                inside = sum(
                    1 for s in spans
                    if rx0 <= (s[0] + s[2]) / 2.0 <= rx1
                    and ry0 <= (s[1] + s[3]) / 2.0 <= ry1
                )
                if inside < 4:
                    continue
            if reg.source == "opencv-rules":
                rule_candidates.append(reg)
            else:
                grid_candidates.append(reg)

    # Fuse only grid tables (overlapping/abutting left+right halves of the same
    # table). Keep `opencv-rules` strictly as a non-overlapping fallback so a
    # wide horizontal-rule stack can never bridge two distinct tables together.
    tables = merge_table_regions(grid_candidates, page_w, page_h)
    for reg in rule_candidates:
        if not any(overlap_ratio(reg.rect, t.rect) > 0.15 for t in tables):
            tables.append(reg)

    # 3. SPARTAN borderless whitespace tables (strictly outside ruled tables).
    # Collect vector drawing midpoints/lengths so CAD schematics with scattered
    # numeric dimension labels ("23.40", "W", "Ø4.50") are never mistaken for a
    # borderless table. Note: straight H/V CAD lines have zero height or width
    # (area == 0), so we test midpoint containment rather than area overlap!
    drawing_Segs: list[tuple[float, float, float]] = []
    try:
        for d in page.get_drawings():
            dr = d.get("rect")
            if dr is not None:
                r = [float(dr.x0), float(dr.y0), float(dr.x1), float(dr.y1)]
                if is_outer_frame(r, page_w, page_h):
                    continue
                span_len = max(r[2] - r[0], r[3] - r[1])
                if span_len >= 3.0:
                    drawing_Segs.append(((r[0] + r[2]) / 2.0,
                                         (r[1] + r[3]) / 2.0,
                                         span_len))
    except Exception:
        pass

    blocked = [t.rect for t in tables] + chrome_rects
    for reg in detect_whitespace_tables(spans, blocked, page_w, page_h):
        if any(overlap_ratio(reg.rect, t.rect) > 0.15 for t in tables):
            continue
        # A true borderless table does not enclose a dense cluster of CAD lines.
        if reg.source == "whitespace-table" and drawing_Segs:
            rx0, ry0, rx1, ry1 = reg.rect
            inner_paths = sum(
                1 for mx, my, _ln in drawing_Segs
                if rx0 <= mx <= rx1 and ry0 <= my <= ry1
            )
            if inner_paths >= 10:
                continue
        tables.append(reg)

    # Supplier-profile table filter: drop irrelevant tables whose text matches
    # any user-configured substring (e.g. "diameter of idling rollers").
    pats = [p.strip().lower() for p in (skip_table_patterns or []) if p and p.strip()]
    if pats and tables:
        kept: list[DetectedRegion] = []
        for reg in tables:
            try:
                t_txt = page.get_text("text", clip=fitz.Rect(*reg.rect)).lower()
            except Exception:
                t_txt = ""
            if any(pat in t_txt for pat in pats):
                continue
            kept.append(reg)
        tables = kept

    return tables


# ------------------------------------------- stage B: images & drawings

def _detect_visual_objects(page, page_arr: np.ndarray | None,
                           blocked_rects: list[list[float]],
                           chrome_rects: list[list[float]],
                           page_w: float, page_h: float,
                           dpi: int) -> list[DetectedRegion]:
    found: list[DetectedRegion] = []
    skip_rects = blocked_rects + chrome_rects

    # 1. Embedded raster images (including wide, low-profile CAD cross-section
    # strips such as belt profile drawings).
    img_rects: list[list[float]] = []
    try:
        seen_xrefs = set()
        for info in page.get_images(full=True):
            xref = info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            for r in page.get_image_rects(xref):
                rect = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
                w_pt, h_pt = rect[2] - rect[0], rect[3] - rect[1]
                normal_img = w_pt >= 36.0 and h_pt >= 36.0
                wide_strip = w_pt >= 90.0 and h_pt >= 14.0
                if (not (normal_img or wide_strip)
                        or is_outer_frame(rect, page_w, page_h)
                        or _is_margin_chrome(rect, page_w, page_h)):
                    continue
                if any(overlap_ratio(rect, b) > 0.45 for b in skip_rects):
                    continue
                img_rects.append(rect)
    except Exception:
        pass

    # Only merge directly touching tiled image strips (gap=2pt), never distant
    # photos and header logos.
    for rect in _merge_rects(img_rects, gap=2.0):
        if is_outer_frame(rect, page_w, page_h):
            continue
        patch = _crop_rgb(page_arr, rect, dpi=dpi)
        role = classify_visual_role(patch, is_vector_cluster=False)
        w_pt, h_pt = int(rect[2] - rect[0]), int(rect[3] - rect[1])
        found.append(DetectedRegion(
            rect=_pad_rect(rect, page_w, page_h, pad=2.0),
            role=role,
            confidence=0.90,
            source="embedded-image",
            summary=f"{w_pt}×{h_pt} pt {'drawing' if role == 'technical_drawing' else 'photo'}",
        ))

    # 2. Vector graphics / CAD drawings (dense clusters of PDF vector paths).
    vec_rects: list[list[float]] = []
    vec_has_fill: list[bool] = []
    all_blocked = skip_rects + [f.rect for f in found]
    try:
        for d in page.get_drawings():
            r = d.get("rect")
            if r is None:
                continue
            rect = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
            w_pt, h_pt = rect[2] - rect[0], rect[3] - rect[1]
            if is_outer_frame(rect, page_w, page_h) or _is_margin_chrome(rect, page_w, page_h):
                continue
            # Skip full-width thin horizontal rules / dividers.
            if (h_pt < 2.5 and w_pt > 0.45 * page_w) or (w_pt < 2.5 and h_pt > 0.45 * page_h):
                continue
            if any(overlap_ratio(rect, b) > 0.40 for b in all_blocked):
                continue
            vec_rects.append(rect)
            vec_has_fill.append(d.get("fill") is not None)
    except Exception:
        pass

    # Group vector paths and keep clusters that look like real illustrations or
    # CAD drawings (including wide, low-profile belt/profile cross-sections).
    if vec_rects:
        merged_vecs = _merge_rects(vec_rects, gap=10.0)
        for rect in merged_vecs:
            w_pt, h_pt = rect[2] - rect[0], rect[3] - rect[1]
            if is_outer_frame(rect, page_w, page_h):
                continue
            if any(overlap_ratio(rect, b) > 0.45 for b in all_blocked):
                continue
            members = [i for i, vr in enumerate(vec_rects)
                       if overlap_ratio(vr, rect) > 0.5]
            normal_size = w_pt >= 45.0 and h_pt >= 32.0
            wide_cad_profile = w_pt >= 90.0 and h_pt >= 14.0 and len(members) >= 8
            if not (normal_size or wide_cad_profile):
                continue
            filled_large = any(
                vec_has_fill[i] and rect_area(vec_rects[i]) >= 3000.0
                for i in members
            )
            if len(members) < 5 and not filled_large:
                continue
            # Skip plain solid-color banner boxes that contain only text (e.g.
            # red section header bars).
            try:
                txt = page.get_text("text", clip=fitz.Rect(*rect)).strip()
            except Exception:
                txt = ""
            if len(members) <= 2 and txt:
                continue

            patch = _crop_rgb(page_arr, rect, dpi=dpi)
            role = classify_visual_role(patch, is_vector_cluster=True)
            found.append(DetectedRegion(
                rect=_pad_rect(rect, page_w, page_h, pad=4.0),
                role=role,
                confidence=0.82,
                source="vector-drawing",
                summary=f"{int(w_pt)}×{int(h_pt)} pt {'drawing' if role == 'technical_drawing' else 'graphic'}",
            ))

    # 3. OpenCV fallback for wide/complex CAD drawings that PDFs store inside
    # nested Form XObjects or clipped masks missed by get_drawings()/get_images().
    if page_arr is not None:
        all_blocked = skip_rects + [f.rect for f in found]
        for reg in _detect_opencv_drawings(page, page_arr, all_blocked,
                                           page_w, page_h, dpi=dpi):
            found.append(reg)

    return _merge_adjacent_drawings(found, page_w, page_h)


def _merge_adjacent_drawings(regions: list[DetectedRegion],
                             page_w: float, page_h: float) -> list[DetectedRegion]:
    """Unify multi-part CAD schematics (e.g. a belt cross-section + adjacent
    zoomed detail callout or top/side orthographic views) into one Technical
    Drawing box while leaving `product_image` photos untouched."""
    photos = [r for r in regions if r.role != "technical_drawing"]
    drawings = [r for r in regions if r.role == "technical_drawing"]
    if len(drawings) <= 1:
        return regions

    n = len(drawings)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        a = drawings[i].rect
        for j in range(i + 1, n):
            b = drawings[j].rect
            h_gap = max(b[0] - a[2], a[0] - b[2])
            v_gap = max(b[1] - a[3], a[1] - b[3])
            h_ov = min(a[2], b[2]) - max(a[0], b[0])
            v_ov = min(a[3], b[3]) - max(a[1], b[1])
            min_w = max(1.0, min(a[2] - a[0], b[2] - b[0]))
            min_h = max(1.0, min(a[3] - a[1], b[3] - b[1]))
            # Side-by-side views in the same horizontal band, or stacked
            # orthographic views directly above/below one another.
            side_by_side = h_gap <= 32.0 and (v_ov >= 0.20 * min_h or v_gap <= 12.0)
            stacked_views = v_gap <= 16.0 and h_ov >= 0.35 * min_w
            if side_by_side or stacked_views:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[DetectedRegion]] = {}
    for i, reg in enumerate(drawings):
        groups.setdefault(find(i), []).append(reg)

    merged_drawings: list[DetectedRegion] = []
    for grp in groups.values():
        if len(grp) == 1:
            merged_drawings.append(grp[0])
            continue
        rect = [
            min(r.rect[0] for r in grp),
            min(r.rect[1] for r in grp),
            max(r.rect[2] for r in grp),
            max(r.rect[3] for r in grp),
        ]
        if is_outer_frame(rect, page_w, page_h):
            merged_drawings.extend(grp)
            continue
        best = max(grp, key=lambda r: r.confidence)
        w_pt, h_pt = int(rect[2] - rect[0]), int(rect[3] - rect[1])
        merged_drawings.append(DetectedRegion(
            rect=rect,
            role="technical_drawing",
            confidence=best.confidence,
            source=best.source,
            summary=f"{w_pt}×{h_pt} pt drawing",
        ))
    return photos + merged_drawings


def _detect_opencv_drawings(page, page_arr: np.ndarray,
                            blocked_rects: list[list[float]],
                            page_w: float, page_h: float,
                            dpi: int = 150) -> list[DetectedRegion]:
    """Find non-text technical drawings (e.g. wide horizontal belt profiles
    with dimension arrows) directly on the page raster outside already-detected
    tables, images, chrome, and text paragraphs."""
    try:
        import cv2
    except Exception:
        return []

    h, w = page_arr.shape[:2]
    zoom = dpi / 72.0
    gray = cv2.cvtColor(page_arr, cv2.COLOR_RGB2GRAY) if page_arr.ndim == 3 else page_arr
    ink = (gray < 225).astype(np.uint8) * 255

    # Mask out already-known tables, images, and chrome.
    for r in blocked_rects:
        x0 = max(0, int((r[0] - 2) * zoom))
        y0 = max(0, int((r[1] - 2) * zoom))
        x1 = min(w, int((r[2] + 2) * zoom))
        y1 = min(h, int((r[3] + 2) * zoom))
        ink[y0:y1, x0:x1] = 0

    # Mask out multi-word text blocks (keep single-char dimension labels like
    # "W" or "8" unmasked so dimension arrows stay connected to the drawing).
    try:
        for blk in page.get_text("dict").get("blocks", []):
            if blk.get("type", 0) != 0:
                continue
            txt = " ".join(
                s.get("text", "")
                for ln in blk.get("lines", [])
                for s in ln.get("spans", [])
            ).strip()
            if len(txt) <= 4:
                continue
            bb = blk.get("bbox")
            if not bb:
                continue
            x0 = max(0, int((bb[0] - 2) * zoom))
            y0 = max(0, int((bb[1] - 2) * zoom))
            x1 = min(w, int((bb[2] + 2) * zoom))
            y1 = min(h, int((bb[3] + 2) * zoom))
            ink[y0:y1, x0:x1] = 0
    except Exception:
        pass

    # Dilate to connect cross-section hatches with their nearby dimension lines.
    k = max(5, int(round(dpi * 0.08)))
    closed = cv2.morphologyEx(
        ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k * 2, k)))
    dil = cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))

    results: list[DetectedRegion] = []
    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        # Tighten back to actual ink bounds inside the dilated contour.
        roi = ink[y:y + ch, x:x + cw]
        nz = cv2.findNonZero(roi)
        if nz is None:
            continue
        ix, iy, iw, ih = cv2.boundingRect(nz)
        rect = [(x + ix) / zoom, (y + iy) / zoom,
                (x + ix + iw) / zoom, (y + iy + ih) / zoom]
        w_pt, h_pt = rect[2] - rect[0], rect[3] - rect[1]
        if is_outer_frame(rect, page_w, page_h) or _is_margin_chrome(rect, page_w, page_h):
            continue
        # Must be a substantial graphic/CAD drawing (not a lone thin divider line).
        if not ((w_pt >= 90.0 and h_pt >= 16.0) or (w_pt >= 55.0 and h_pt >= 38.0)):
            continue
        if any(overlap_ratio(rect, b) > 0.35 for b in blocked_rects):
            continue
        # Reject plain solid divider lines (very low vertical ink distribution).
        ink_roi = ink[y + iy:y + iy + ih, x + ix:x + ix + iw]
        row_has_ink = (ink_roi.sum(axis=1) > 0).mean()
        ink_density = float((ink_roi > 0).mean())
        if row_has_ink < 0.25 or ink_density < 0.03:
            continue

        patch = _crop_rgb(page_arr, rect, dpi=dpi)
        role = classify_visual_role(patch, is_vector_cluster=True)
        results.append(DetectedRegion(
            rect=_pad_rect(rect, page_w, page_h, pad=4.0),
            role=role,
            confidence=0.78,
            source="opencv-drawing",
            summary=f"{int(w_pt)}×{int(h_pt)} pt {'drawing' if role == 'technical_drawing' else 'graphic'}",
        ))
    return results


# --------------------------------------------------- stage C: text regions

def _detect_text_regions(page, blocked_rects: list[list[float]],
                         table_rects: list[list[float]],
                         chrome_rects: list[list[float]],
                         page_w: float, page_h: float) -> list[DetectedRegion]:
    """Detect title, description, feature list and certification text blocks."""
    try:
        raw = page.get_text("dict")
    except Exception:
        return []

    skip_rects = blocked_rects + chrome_rects
    candidates = []
    all_sizes = []
    for blk in raw.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        bb = blk.get("bbox")
        if not bb:
            continue
        rect = [float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])]
        if (rect[2] - rect[0] < 16.0 or rect[3] - rect[1] < 7.0
                or is_outer_frame(rect, page_w, page_h)):
            continue
        # Never let an embedded photo's white margin suppress a top-of-page
        # Title heading; only tables and repeated page chrome block top titles.
        is_top_zone = rect[1] < 0.20 * page_h and (rect[3] - rect[1]) <= 80.0
        hard_blockers = table_rects + chrome_rects
        if any(overlap_ratio(rect, b) > 0.35 for b in hard_blockers):
            continue
        if not is_top_zone and any(overlap_ratio(rect, b) > 0.35 for b in skip_rects):
            continue

        lines = []
        sizes = []
        for ln in blk.get("lines", []):
            txt = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
            if txt:
                lines.append(txt)
            for s in ln.get("spans", []):
                sz = float(s.get("size") or 0.0)
                if sz > 0 and (s.get("text") or "").strip():
                    sizes.append(sz)
        if not lines or not sizes:
            continue
        text = "\n".join(lines)
        if _is_margin_chrome(rect, page_w, page_h, text=text):
            continue
        # Skip standalone URLs or bare page numbers anywhere in the margin.
        if all(_CHROME_TEXT_RE.match(ln.strip()) for ln in lines):
            continue
        all_sizes.extend(sizes)
        candidates.append({
            "rect": rect,
            "lines": lines,
            "text": text,
            "max_size": max(sizes),
            "med_size": sorted(sizes)[len(sizes) // 2],
        })

    if not candidates or not all_sizes:
        return []

    body_size = sorted(all_sizes)[len(all_sizes) // 2]
    candidates.sort(key=lambda c: (c["rect"][1], c["rect"][0]))

    # Pre-identify bullet-list blocks (handling multi-line wrapped bullets:
    # 2 bullets wrapped across 5 lines still has bullet_count >= 2 and ratio >= 0.25).
    bullet_indices = set()
    for i, c in enumerate(candidates):
        lns = c["lines"]
        bc = sum(1 for ln in lns if _BULLET_RE.match(ln))
        if (bc >= 2 and bc / len(lns) >= 0.25) or (
                bc >= 1 and len(lns) >= 2 and _BULLET_RE.match(lns[0])):
            bullet_indices.add(i)

    # Absorb short single-band section headings directly above a bullet list
    # (e.g. "Product Features and Functional Benefits" or "Important Notes")
    # into that feature_list box instead of creating a standalone Description.
    # Note: PyMuPDF splits mixed-font headings on one visual row into 2 `lines`
    # entries, so we test visual box height (<= 28pt) rather than len(lines)==1.
    absorbed: set[int] = set()
    for i, c in enumerate(candidates):
        r = c["rect"]
        if i in bullet_indices or (r[3] - r[1]) > 28.0:
            continue
        for bi in bullet_indices:
            br = candidates[bi]["rect"]
            vgap = br[1] - r[3]
            if -4.0 <= vgap <= 22.0 and abs(r[0] - br[0]) <= 32.0 and r[2] <= br[2] + 60.0:
                candidates[bi]["rect"] = [
                    min(br[0], r[0]), min(br[1], r[1]),
                    max(br[2], r[2]), max(br[3], r[3]),
                ]
                candidates[bi]["lines"] = c["lines"] + candidates[bi]["lines"]
                candidates[bi]["text"] = "\n".join(candidates[bi]["lines"])
                absorbed.add(i)
                break

    results: list[DetectedRegion] = []
    title_picked = False

    for i, c in enumerate(candidates):
        if i in absorbed:
            continue
        rect = c["rect"]
        lines = c["lines"]
        text = c["text"]
        one_line_text = " ".join(ln.strip() for ln in lines if ln.strip())
        box_h = rect[3] - rect[1]
        clean_lines = [ln for ln in lines if not ocr.looks_garbled(ln)]
        preview = (clean_lines[0] if clean_lines else "(garbled font — will OCR)")[:48]

        # Check Title FIRST so a large product title directly above the top
        # spec table (e.g. "MP80 NP" / "SM127 FG" / "MP80 (Micro Pitch Series)")
        # is never dropped as a table caption. Allow up to 75pt height in the
        # top 20% of the page so 2-line / large-font Sprocket & Flight headings
        # are caught cleanly too.
        is_title = (not title_picked
                    and i not in bullet_indices
                    and rect[1] < 0.20 * page_h
                    and len(lines) <= 3
                    and box_h <= 75.0
                    and c["max_size"] >= max(body_size * 1.30, 13.5))

        # Skip short single-band table/section captions (e.g. "MP80 C Technical
        # Information", which PyMuPDF often splits into 2 spans/lines because
        # the model code is bold-italic and "Technical Information" is regular).
        if not is_title and i not in bullet_indices and box_h <= 28.0:
            if _SECTION_HDR_RE.search(one_line_text):
                continue
            if (len(one_line_text) <= 65
                    and any(-2.0 <= tr[1] - rect[3] <= 20.0
                            and rect[0] >= tr[0] - 18.0
                            and rect[2] <= tr[2] + 45.0
                            for tr in table_rects)):
                continue

        role = None
        conf = 0.72
        if is_title:
            role = "title"
            conf = 0.88
            title_picked = True
        elif i in bullet_indices:
            role = "feature_list"
            conf = 0.82
        elif (len(lines) <= 3 and len(one_line_text) <= 100
              and _CERT_RE.search(one_line_text)
              and len(one_line_text.split()) <= 12):
            role = "certifications"
            conf = 0.75
        elif len(one_line_text) >= 45 or (box_h > 26.0 and len(one_line_text) >= 24):
            role = "description"
            conf = 0.72

        if role and role in ROLE_MAP:
            results.append(DetectedRegion(
                rect=_pad_rect(rect, page_w, page_h, pad=3.0),
                role=role,
                confidence=conf,
                source="text-block",
                summary=preview,
            ))

    return results


# -------------------------------------------------------------- public API

def detect_page_objects(
    pdf_path: str,
    page_no: int,
    doc=None,
    existing_rects: list[list[float]] | None = None,
    categories: set[str] | None = None,
    dpi: int = 150,
    plumber_pdf=None,
    edge_cache: dict | None = None,
    skip_table_patterns: list[str] | None = None,
) -> list[DetectedRegion]:
    """Detect candidate tables, images, drawings, and text blocks on one page.

    `categories`: subset of `{"table", "image", "text"}` (default: all three).
    `existing_rects`: user annotations already on this page; overlapping
    candidates (IoU > 0.45 or overlap_ratio > 0.65) are skipped so re-running
    auto-detect never duplicates existing selections.
    """
    cats = {"table", "image", "text"} if categories is None else set(categories)
    existing = list(existing_rects or [])

    own_doc = doc is None
    if own_doc:
        doc = fitz.open(pdf_path)
    try:
        page = doc[page_no]
        page_w, page_h = float(page.rect.width), float(page.rect.height)
        chrome_rects = _detect_repeated_chrome(doc, page_no, page_w, page_h,
                                               edge_cache=edge_cache)
        try:
            page_arr = _render_page_rgb(page, dpi=dpi)
        except Exception:
            page_arr = None

        accepted: list[DetectedRegion] = []

        def _add_if_new(candidates: list[DetectedRegion]) -> None:
            for cand in candidates:
                if any(rect_iou(cand.rect, e) > 0.45
                       or overlap_ratio(cand.rect, e) > 0.65
                       for e in existing):
                    continue
                if any(overlap_ratio(cand.rect, a.rect) > 0.55 for a in accepted):
                    continue
                accepted.append(cand)

        # Priority order: tables > visual objects > text blocks.
        tables = _detect_tables(pdf_path, page_no, page, page_arr,
                                chrome_rects, page_w, page_h, dpi=dpi,
                                plumber_pdf=plumber_pdf,
                                skip_table_patterns=skip_table_patterns)
        if "table" in cats:
            _add_if_new(tables)

        table_rects = [t.rect for t in tables]
        if "image" in cats or "text" in cats:
            visuals = _detect_visual_objects(page, page_arr, table_rects,
                                             chrome_rects, page_w, page_h, dpi=dpi)
            if "image" in cats:
                _add_if_new(visuals)
        else:
            visuals = []

        if "text" in cats:
            blocked = table_rects + [v.rect for v in visuals]
            texts = _detect_text_regions(page, blocked, table_rects,
                                         chrome_rects, page_w, page_h)
            _add_if_new(texts)

        # Reading order: banded top-to-bottom, then left-to-right.
        accepted.sort(key=lambda r: (round(r.rect[1] / 16.0), r.rect[0]))
        return accepted
    finally:
        if own_doc:
            doc.close()
