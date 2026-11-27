"""The automatic processing stage.

For every annotation of a product:
  image roles -> render, lasso-mask, trim white border, resize, save
  table roles -> pdfplumber extraction, save CSV, keep rows for mapping
  text roles  -> text layer / OCR, save txt, autofill empty product fields

Then writes the product folder's metadata.json:

    <export>/<product_slug>/
        images/hero.png, alternate.png ...
        drawings/drawing.png ...
        tables/technical.csv, dimensions.csv ...
        ocr/description.txt ...
        metadata.json
"""

from __future__ import annotations

import csv
import os

from ..export import build_metadata, product_slug, write_json
from ..models import STATUS_COMPLETE, STATUS_PROCESSED
from ..pdfcompat import fitz
from ..schema import ROLE_BASENAME, ROLE_MAP, SECONDARY_BASENAME
from ..export import slugify
from . import image_ops, llm, ocr, tables, textfix


def _asset_name(role_key: str, label: str, index: int, taken: set) -> str:
    """hero / alternate / alternate_02 ... honoring a user label first."""
    if label:
        base = slugify(label)
    elif index == 0:
        base = ROLE_BASENAME.get(role_key, role_key)
    else:
        secondary = SECONDARY_BASENAME.get(role_key, ROLE_BASENAME.get(role_key, role_key))
        base = secondary if (index == 1 and secondary != ROLE_BASENAME.get(role_key)) \
            else f"{secondary}_{index:02d}"
    name, n = base, 2
    while name in taken:
        name = f"{base}_{n:02d}"
        n += 1
    taken.add(name)
    return name


def _write_csv(path: str, rows: list) -> None:
    # utf-8-sig so double-clicking the CSV opens correctly in Excel
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerows(rows)


def _first_line(text: str, limit: int = 200) -> str:
    for line in text.splitlines():
        line = " ".join(line.split())
        if line:
            return line[:limit]
    return ""


def _autofill(product, ann, text: str) -> None:
    """Push extracted text into product fields. The description is rebuilt
    separately from ALL description annotations - see Project.rebuild_description."""
    if not text:
        return
    if ann.role == "title":
        if not product.title.strip() or ocr.looks_garbled(product.title):
            product.title = _first_line(text)
    elif ann.role == "certifications":
        if not any(f["name"] == "Approved" for f in product.features):
            product.features.append({"name": "Approved", "value": _first_line(text)})


def enrich_product(project, product, anns, client, progress=None) -> dict:
    """Optional local-LLM stage: spacing proofread (whitespace-guarded, so it
    can never alter data) and description translation. Mutates the product /
    annotation results in place. Returns a small info dict for reporting."""
    s = project.settings
    scope = s.get("llm_proofread", "prose")
    locales = [loc for loc in (s.get("llm_translate_locales") or []) if loc]
    info = {"model": client.model, "proofread": 0, "translated": [],
            "skipped_guard": 0}

    if scope in ("prose", "all"):
        if progress:
            progress(f"{product.display_title()}: proofreading text (LLM)")
        for ann in anns:
            role = ROLE_MAP.get(ann.role)
            if role and role.kind == "text" and (ann.result or {}).get("text"):
                fixed, changed = client.proofread(ann.result["text"])
                # Deterministic pass after the LLM catches the glued runs the
                # model is inconsistent about ("Standardbelt", "beltpull").
                fixed, seg = textfix.repair_spacing(
                    fixed, set(s.get("protected_words") or ()))
                ann.result["text"] = fixed
                if changed or seg:
                    info["proofread"] += 1
        # Description is derived from the (now proofread) annotation texts.
        project.rebuild_description(product)
        if product.title.strip():
            product.title, changed = client.proofread(product.title)
            info["proofread"] += int(changed)

    if scope == "all":
        # Feature/attribute VALUES: safe only because the whitespace guard
        # guarantees no digit/unit/code can change. Names left untouched.
        for feat in product.features:
            feat["value"], changed = client.proofread(feat.get("value", ""))
            info["proofread"] += int(changed)
        for part in product.parts:
            attrs = part.get("attributes") or {}
            for key in list(attrs):
                attrs[key], changed = client.proofread(attrs[key])
                info["proofread"] += int(changed)

    # Translation: description only. Never features/parts (would corrupt the
    # queryable EAV data); never model-code titles.
    if locales and product.description.strip():
        for loc in locales:
            if progress:
                progress(f"{product.display_title()}: translating -> {loc} (LLM)")
            translated = client.translate(product.description, loc)
            if translated:
                product.translations.setdefault(loc, {})["description"] = translated
                info["translated"].append(loc)
    return info


def export_pages(doc, pages: list, pdir: str, dpi: int = 150) -> list:
    """Save each whole source page a product spans into pages/ : one rendered
    PNG per page, plus an exact vector pages.pdf of all of them. Returns the
    per-page file records for metadata."""
    folder = os.path.join(pdir, "pages")
    os.makedirs(folder, exist_ok=True)
    zoom = max(dpi, 72) / 72.0
    records = []
    for p in pages:
        rel = f"pages/page_{p + 1}.png"
        pix = doc[p].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        pix.save(os.path.join(pdir, rel))
        records.append({"page": p + 1, "image": rel})
    # Exact vector copy of the source pages (small, reopenable in any viewer).
    sub = fitz.open()
    try:
        for p in pages:
            sub.insert_pdf(doc, from_page=p, to_page=p)
        sub.save(os.path.join(folder, "pages.pdf"))
    finally:
        sub.close()
    return records


def process_product(project, product, out_root: str, doc=None,
                    progress=None, llm_client=None) -> str:
    """Run the full pipeline for one product. Returns the product directory."""
    own_doc = doc is None
    if own_doc:
        doc = fitz.open(project.pdf_path)
    if llm_client is None and project.settings.get("llm_enabled"):
        llm_client = llm.OllamaClient(
            host=project.settings.get("llm_host", llm.DEFAULT_HOST),
            model=project.settings.get("llm_model", llm.DEFAULT_MODEL))
    try:
        settings = project.settings
        anns = project.annotations_for_product(product.id)

        # Text pass first so an annotated title can name the product folder.
        # Reading order (page, top, left) so multi-annotation descriptions
        # concatenate the way they appear in the catalog.
        pure_ocr = (settings.get("extraction_mode", "ocr") == "ocr"
                    and settings.get("ocr_engine", "auto") != "text-only")
        text_anns = sorted(
            (a for a in anns
             if ROLE_MAP.get(a.role) and ROLE_MAP[a.role].kind == "text"),
            key=lambda a: (a.page,
                           a.rect[1] if a.rect else 0.0,
                           a.rect[0] if a.rect else 0.0))
        for ann in text_anns:
            role = ROLE_MAP[ann.role]
            if progress:
                progress(f"{product.display_title()}: extracting {role.label}")
            res = None
            # Text blocks are OCR'd at >=600 DPI: measured on a real catalog
            # page, 300 DPI loses the spaces inside long lines
            # ("Standardbelt", "customerservice") while 600 DPI reads them
            # correctly, at no extra cost - the detector downscales to
            # max_side_len anyway, but recognition crops from the full-
            # resolution render, which is where the spaces are decided.
            text_dpi = max(settings.get("crop_dpi", 300), 600)
            if pure_ocr:
                eng = settings.get("ocr_engine", "auto")
                res = ocr.raster_ocr(doc, ann.page, ann.rect,
                                     ann.polygon or None,
                                     engine="auto" if eng == "auto" else eng,
                                     dpi=text_dpi)
            if res is None or not res.get("text"):
                res = ocr.extract_text(doc, ann.page, ann.rect,
                                       ann.polygon or None,
                                       engine=settings.get("ocr_engine", "auto"),
                                       dpi=text_dpi)
            text = res["text"]
            # Deterministic glued-word repair - runs with or without the LLM,
            # inserts spaces only, so it can never alter data.
            if settings.get("auto_spacing_fix", True):
                text, _fixed = textfix.repair_spacing(
                    text, set(settings.get("protected_words") or ()))
            ann.result = {"text": text, "engine": res["engine"]}
            _autofill(product, ann, text)
        # The description field is always derived from the description
        # annotations, so a stale draw-time preview can never survive here.
        project.rebuild_description(product)

        # Optional LLM enrichment (proofread + translate) before anything is
        # written, so the .txt files, folder slug and metadata all reflect it.
        if settings.get("llm_enabled") and llm_client is not None:
            try:
                enrich_product(project, product, anns, llm_client, progress)
            except Exception as exc:  # never let the LLM stage break export
                if progress:
                    progress(f"{product.display_title()}: LLM stage skipped ({exc})")

        slug = product_slug(product)
        pdir = os.path.join(out_root, slug)
        os.makedirs(pdir, exist_ok=True)

        # Whole source pages this product spans (reference context).
        if settings.get("export_full_pages", True):
            pages = sorted({a.page for a in anns})
            if pages:
                if progress:
                    progress(f"{product.display_title()}: saving {len(pages)} "
                             f"source page(s)")
                export_pages(doc, pages, pdir,
                             settings.get("page_image_dpi", 150))

        taken: dict = {}
        counters: dict = {}
        for ann in anns:
            role = ROLE_MAP.get(ann.role)
            if role is None:
                continue
            index = counters.get(ann.role, 0)
            counters[ann.role] = index + 1
            folder_name = role.folder or "ocr"
            names_in_folder = taken.setdefault(folder_name, set())
            result: dict = {}
            try:
                if role.kind == "image":
                    if progress:
                        progress(f"{product.display_title()}: cropping {role.label}")
                    img = image_ops.process_crop(doc, ann.page, ann.rect,
                                                 ann.polygon or None, settings,
                                                 role=ann.role)
                    folder = os.path.join(pdir, role.folder)
                    os.makedirs(folder, exist_ok=True)
                    fmt = settings.get("image_format", "png")
                    ext = "jpg" if fmt.lower() in ("jpeg", "jpg") else "png"
                    name = _asset_name(ann.role, ann.label, index, names_in_folder)
                    rel = f"{role.folder}/{name}.{ext}"
                    image_ops.save_image(img, os.path.join(pdir, rel), fmt,
                                         settings.get("jpeg_quality", 92))
                    result = {"file": rel, "size": [img.width, img.height]}

                elif role.kind == "table":
                    if progress:
                        progress(f"{product.display_title()}: extracting {role.label}")
                    folder = os.path.join(pdir, role.folder)
                    os.makedirs(folder, exist_ok=True)
                    name = _asset_name(ann.role, ann.label, index, names_in_folder)
                    # Reference crop first: even a failed extraction leaves
                    # the source image for manual entry.
                    ref = image_ops.reference_crop(doc, ann.page, ann.rect,
                                                   ann.polygon or None, settings)
                    result["image"] = f"{role.folder}/{name}.png"
                    image_ops.save_image(ref, os.path.join(pdir, result["image"]))
                    rows, tinfo = tables.extract_table(
                        project.pdf_path, ann.page, ann.rect,
                        ocr_engine=settings.get("ocr_engine", "auto"),
                        dpi=settings.get("crop_dpi", 300),
                        mode=settings.get("extraction_mode", "ocr"))
                    if rows:
                        rel = f"{role.folder}/{name}.csv"
                        _write_csv(os.path.join(pdir, rel), rows)
                        result.update({"file": rel, "rows": rows})
                        if tinfo.get("garbled_cells") or tinfo.get("suspect_cells"):
                            result["extraction"] = tinfo
                            if tinfo.get("unreadable_cells"):
                                hint = (" - install an OCR engine "
                                        "(pip install rapidocr onnxruntime)"
                                        if tinfo.get("ocr_missing") else "")
                                result["warning"] = (
                                    f"{tinfo['unreadable_cells']} cell(s) had an "
                                    f"unmapped font and could not be read{hint}")
                    else:
                        result.update({"error": "no table detected in selection",
                                       "rows": None})

                else:  # text - extracted in the first pass; write files now
                    result = dict(ann.result or {})
                    folder = os.path.join(pdir, "ocr")
                    os.makedirs(folder, exist_ok=True)
                    name = _asset_name(ann.role, ann.label, index, names_in_folder)
                    ref = image_ops.reference_crop(doc, ann.page, ann.rect,
                                                   ann.polygon or None, settings)
                    result["image"] = f"ocr/{name}.png"
                    image_ops.save_image(ref, os.path.join(pdir, result["image"]))
                    text = result.get("text", "")
                    if text:
                        rel = f"ocr/{name}.txt"
                        with open(os.path.join(pdir, rel), "w", encoding="utf-8") as fh:
                            fh.write(text + "\n")
                        result["file"] = rel
            except Exception as exc:  # keep going; report per annotation
                result["error"] = str(exc)
            ann.result = result

        write_json(os.path.join(pdir, "metadata.json"),
                   build_metadata(project, product, anns))

        if product.status != STATUS_COMPLETE:
            product.status = STATUS_PROCESSED
        return pdir
    finally:
        if own_doc:
            doc.close()
