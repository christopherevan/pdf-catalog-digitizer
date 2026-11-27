"""Whole-catalog / page-range automatic digitization.

Turns a raw supplier PDF (or a selected page range) into a populated `Project`
with grouped `Product` entries and typed `Annotation` assets:

  1. Runs `detect_page_objects` on each candidate page.
  2. Filters out non-product pages (covers, tables of contents, company intro
     prose, pure section dividers, engineering formula pages).
  3. Pairs 2-page product spreads (e.g. a left-hand Hero / Applications page
     facing its right-hand Technical Datasheet page) and consecutive pages
     sharing the same model title into a single `Product`.
  4. Autofills product titles (with targeted OCR fallback when the heading font
     has no ToUnicode map) and derives descriptions.
"""

from __future__ import annotations

import re

from ..models import Annotation, DEFAULT_SKIP_PAGE_PATTERNS, Product, Project
from ..pdfcompat import fitz
from ..schema import ROLE_MAP
from . import layout, ocr

_TOC_LEADER_RE = re.compile(r"(?:\.\s*){5,}\d+")
_PAREN_SUBTITLE_RE = re.compile(r"\s*\([^)]*\)")
_SERIES_SUFFIX_RE = re.compile(r"\b(?:modular\s+belt\s+)?series\b", re.IGNORECASE)
_NON_PRODUCT_TITLE_RE = re.compile(
    r"\b(?:engineering\s+information|technical\s+guide|design\s+guide|"
    r"chemical\s+resistance|conveyor\s+design|installation|table\s+of\s+contents)\b",
    re.IGNORECASE,
)
_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_model_key(text: str) -> str:
    """Canonical alphanumeric key so 'MP 80 C', 'MP80 C', and
    'EC254 GT (Friction Top)' / 'EC 254 GT' match cleanly."""
    base = _PAREN_SUBTITLE_RE.sub("", text or "")
    return _ALNUM_RE.sub("", base.lower())


def _refine_accessory_title(title: str, page) -> str:
    """Refine generic series headers on accessory pages (e.g. 'MP80 (Micro
    Pitch Series)' or 'EC127 Series' on a Sprockets / Flights / Dividers page)
    into 'MP80 Sprocket' / 'EC127 Flight' so they don't collide or stay vague."""
    if not title:
        return title
    t_low = title.lower()
    if any(k in t_low for k in ("sprocket", "flight", "divider", "sidewall")):
        return title
    # Only refine when the heading is a generic "* Series" banner (NOT when a
    # specific belt model has a surface subtitle like "(Friction Top)"!).
    if "series" not in t_low:
        return title

    try:
        page_txt = (page.get_text("text") or "").lower()
    except Exception:
        return title

    prefix = _PAREN_SUBTITLE_RE.sub("", title)
    prefix = _SERIES_SUFFIX_RE.sub("", prefix).strip(" -–—/")
    if not prefix:
        return title

    if "flight" in page_txt or "indent" in page_txt:
        return f"{prefix} Flight"
    if "sprocket" in page_txt:
        return f"{prefix} Sprocket"
    if "divider" in page_txt:
        return f"{prefix} Divider"
    return title


def parse_page_spec(spec: str | None, page_count: int) -> list[int]:
    """Parse a 1-based page range string ('16-35, 74-75') into 0-based indices."""
    if not spec or not spec.strip():
        return list(range(page_count))
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a = max(1, int(a_s.strip()))
            b = min(page_count, int(b_s.strip()))
            for p in range(a, b + 1):
                pages.add(p - 1)
        else:
            p = int(part)
            if 1 <= p <= page_count:
                pages.add(p - 1)
    return sorted(pages)


def _is_toc_or_frontmatter(page, regions: list[layout.DetectedRegion]) -> bool:
    """Reject Table-of-Contents / index pages full of dotted leaders or page refs."""
    try:
        txt = page.get_text("text") or ""
    except Exception:
        return False
    low = txt.lower()
    if "table of contents" in low or "\ncontents\n" in low or "\nindex\n" in low:
        return True
    leader_lines = sum(1 for ln in txt.splitlines() if _TOC_LEADER_RE.search(ln))
    return leader_lines >= 4


def _read_title_text(doc, page_no: int, rect: list[float],
                     ocr_engine: str = "auto") -> str:
    """Extract clean single-line title text from a Title region, falling back
    to targeted raster OCR when the heading uses an unmapped font."""
    page = doc[page_no]
    clip = fitz.Rect(*rect) & page.rect
    if clip.is_empty:
        return ""
    raw = page.get_text("text", clip=clip).strip()
    clean_lines = [
        " ".join(ln.split())
        for ln in raw.splitlines()
        if ln.strip() and not ocr.looks_garbled(ln)
    ]
    if clean_lines:
        return " ".join(clean_lines)[:200]
    if ocr_engine != "text-only":
        eng = "auto" if ocr_engine == "auto" else ocr_engine
        res = ocr.raster_ocr(doc, page_no, rect, engine=eng, dpi=300)
        if res and res.get("text"):
            return " ".join(res["text"].split())[:200]
    return ""


def _extract_hero_card_regions(page, model_title: str,
                               page_w: float,
                               page_h: float) -> list[layout.DetectedRegion]:
    """Inspect a left-hand Hero / Applications spread page (immediately before
    a datasheet page for `model_title`) and return its Applications description
    block when the page belongs to the same product.

    In supplier catalogs like Modutech, even-numbered hero pages feature a
    full-bleed product render with a white overlay card in the lower-left
    containing the model heading ('MP80 C') + bulleted application industries.
    """
    target_key = normalize_model_key(model_title)
    if not target_key:
        return []

    try:
        raw = page.get_text("dict")
    except Exception:
        return []

    blocks = []
    page_text_parts = []
    for blk in raw.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        bb = blk.get("bbox")
        if not bb:
            continue
        rect = [float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])]
        if layout.is_outer_frame(rect, page_w, page_h) or layout._is_margin_chrome(rect, page_w, page_h):
            continue
        lines = []
        sizes = []
        for ln in blk.get("lines", []):
            t = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
            if t:
                lines.append(t)
            for s in ln.get("spans", []):
                sz = float(s.get("size") or 0.0)
                if sz > 0 and (s.get("text") or "").strip():
                    sizes.append(sz)
        if not lines:
            continue
        txt = "\n".join(lines)
        if all(layout._CHROME_TEXT_RE.match(ln.strip()) for ln in lines):
            continue
        page_text_parts.append(txt)
        blocks.append({
            "rect": rect,
            "lines": lines,
            "text": txt,
            "max_size": max(sizes) if sizes else 10.0,
        })

    if not blocks:
        return []

    joined_key = normalize_model_key(" ".join(page_text_parts))
    # Confirm this hero page actually names the datasheet's model code!
    if target_key not in joined_key:
        return []

    # Collect the non-title body/application blocks on this hero page and merge
    # stacked blocks inside the same card column into one clean Description box.
    body_rects: list[list[float]] = []
    for b in blocks:
        b_key = normalize_model_key(b["text"])
        # Skip the standalone model-code heading line itself ("MP80 C") so it
        # doesn't duplicate the product title inside description.
        if b_key == target_key and len(b["lines"]) <= 2:
            continue
        if len(b["text"].strip()) < 12:
            continue
        body_rects.append(b["rect"])

    if not body_rects:
        return []

    merged = layout._merge_rects(body_rects, gap=24.0)
    out: list[layout.DetectedRegion] = []
    for r in merged:
        if (r[2] - r[0]) < 40.0 or (r[3] - r[1]) < 20.0:
            continue
        out.append(layout.DetectedRegion(
            rect=layout._pad_rect(r, page_w, page_h, pad=4.0),
            role="description",
            confidence=0.84,
            source="hero-spread",
            summary=f"{model_title} applications",
        ))
    return out


def auto_populate_project(
    pdf_path: str,
    project: Project | None = None,
    pages: list[int] | None = None,
    supplier: str = "",
    map_feature_lists_to_description: bool = False,
    include_titles: bool = True,
    dpi: int = 150,
    progress=None,
) -> tuple[Project, dict]:
    """Automatically detect products & annotations across `pages` (default: all).

    Returns `(project, stats)`.
    """
    if project is None:
        project = Project(pdf_path=pdf_path, supplier=supplier)
    elif supplier and not project.supplier:
        project.supplier = supplier

    stats = {
        "pages_scanned": 0,
        "product_pages": 0,
        "hero_pages_paired": 0,
        "pages_skipped": 0,
        "products_created": 0,
        "annotations_created": 0,
    }

    import pdfplumber

    doc = fitz.open(pdf_path)
    plumber_pdf = None
    try:
        try:
            plumber_pdf = pdfplumber.open(pdf_path)
        except Exception:
            plumber_pdf = None

        target_pages = (list(range(doc.page_count))
                        if pages is None else [p for p in pages if 0 <= p < doc.page_count])
        total = len(target_pages)

        # First pass: run layout detection on each requested page, sharing open
        # PDF handles and the repeated-chrome edge cache across pages.
        per_page: dict[int, list[layout.DetectedRegion]] = {}
        page_is_datasheet: dict[int, bool] = {}
        edge_cache: dict = {}
        skip_table_pats = list(project.settings.get("skip_table_patterns") or [])
        skip_page_pats = [
            p.strip().lower()
            for p in (project.settings.get("skip_page_patterns")
                      if project.settings.get("skip_page_patterns") is not None
                      else DEFAULT_SKIP_PAGE_PATTERNS)
            if p and p.strip()
        ]

        for idx, pno in enumerate(target_pages):
            if progress:
                progress(idx, total, f"Scanning page {pno + 1} / {doc.page_count}…")
            stats["pages_scanned"] += 1
            existing = [a.rect for a in project.annotations_for_page(pno)]
            regs = layout.detect_page_objects(
                pdf_path, pno, doc=doc, existing_rects=existing, dpi=dpi,
                plumber_pdf=plumber_pdf, edge_cache=edge_cache,
                skip_table_patterns=skip_table_pats)
            page = doc[pno]
            if _is_toc_or_frontmatter(page, regs):
                per_page[pno] = []
                page_is_datasheet[pno] = False
                continue

            has_table = any(ROLE_MAP[r.role].kind == "table" for r in regs)
            has_drawing = any(r.role == "technical_drawing" for r in regs)
            has_title = any(r.role == "title" for r in regs)
            # Every real product/accessory datasheet page carries a heading
            # Title plus at least one table or technical drawing; untitled
            # front-matter overview grids (e.g. belt selection matrices or
            # marketing spreads) do not.
            is_ds = has_title and (has_table or has_drawing)
            per_page[pno] = regs
            page_is_datasheet[pno] = is_ds

        # Second pass: build Products, pairing preceding Hero spread pages and
        # merging consecutive continuation pages with the same model title.
        consumed_hero_pages: set[int] = set()
        current_product: Product | None = None
        current_key: str = ""

        ocr_eng = project.settings.get("ocr_engine", "auto")

        def _attach_regions(prod: Product, pno: int,
                            regs: list[layout.DetectedRegion]) -> None:
            page = doc[pno]
            for reg in regs:
                role = reg.role
                if role == "title" and not include_titles:
                    continue
                if map_feature_lists_to_description and role == "feature_list":
                    role = "description"
                if role not in ROLE_MAP:
                    continue
                ann = Annotation(
                    product_id=prod.id,
                    page=pno,
                    kind="rect",
                    rect=list(reg.rect),
                    polygon=[],
                    role=role,
                )
                if ROLE_MAP[role].kind == "text":
                    clip = fitz.Rect(*reg.rect) & page.rect
                    raw = page.get_text("text", clip=clip).strip() if not clip.is_empty else ""
                    clean = "\n".join(
                        ln for ln in raw.splitlines()
                        if ln.strip() and not ocr.looks_garbled(ln)
                    )
                    if clean:
                        ann.result = {"text": clean, "engine": "pdf-text"}
                project.annotations.append(ann)
                stats["annotations_created"] += 1
            project.refresh_status(prod.id)
            project.rebuild_description(prod)

        for pno in target_pages:
            if pno in consumed_hero_pages:
                continue
            if not page_is_datasheet.get(pno, False):
                # Check if pno + 1 is a datasheet whose Hero page is pno; if so,
                # defer pno until we process pno + 1 so they attach to one Product.
                if (pno + 1) in page_is_datasheet and page_is_datasheet[pno + 1]:
                    continue
                stats["pages_skipped"] += 1
                continue

            regs = per_page[pno]
            title_regs = [r for r in regs if r.role == "title"]
            title_text = ""
            if title_regs:
                title_text = _read_title_text(doc, pno, title_regs[0].rect,
                                              ocr_engine=ocr_eng)
            # Skip non-product engineering/calculation reference chapters using
            # the configurable Supplier Profile `skip_page_patterns`.
            low_title = title_text.lower()
            if (any(pat in low_title for pat in skip_page_pats)
                    or (not skip_page_pats and _NON_PRODUCT_TITLE_RE.search(title_text))):
                stats["pages_skipped"] += 1
                continue
            if title_text:
                title_text = _refine_accessory_title(title_text, doc[pno])
            t_key = normalize_model_key(title_text)

            # Continuation page check: ONLY merge when two consecutive pages
            # explicitly carry the same normalized model title!
            is_continuation = False
            if current_product is not None and t_key and current_key and t_key == current_key:
                prev_pages = project.pages_for_product(current_product.id)
                if prev_pages and pno - max(prev_pages) <= 1:
                    is_continuation = True

            if not is_continuation:
                current_product = project.add_product(Product(title=title_text))
                current_key = t_key
                stats["products_created"] += 1

            # Check if the immediately preceding page (pno - 1) is an unclaimed
            # Hero / Applications spread page for this product!
            prev_pno = pno - 1
            if (prev_pno >= 0
                    and not page_is_datasheet.get(prev_pno, False)
                    and prev_pno not in consumed_hero_pages
                    and not project.annotations_for_page(prev_pno)
                    and title_text):
                prev_page = doc[prev_pno]
                pw, ph = float(prev_page.rect.width), float(prev_page.rect.height)
                hero_regs = _extract_hero_card_regions(prev_page, title_text, pw, ph)
                if hero_regs:
                    consumed_hero_pages.add(prev_pno)
                    stats["hero_pages_paired"] += 1
                    stats["product_pages"] += 1
                    _attach_regions(current_product, prev_pno, hero_regs)

            stats["product_pages"] += 1
            _attach_regions(current_product, pno, regs)

        return project, stats
    finally:
        if plumber_pdf is not None:
            try:
                plumber_pdf.close()
            except Exception:
                pass
        doc.close()
