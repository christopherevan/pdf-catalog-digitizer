"""Export helpers: slugs, per-product metadata.json, import_manifest.json.

The metadata shape intentionally follows the Laravel migration
(2026_07_19_000515_create_catalog_tables.php): products with features
(product-level EAV), parts with attribute maps (per-SKU EAV), and an assets
list destined for the catalog_products.assets JSON column.
"""

from __future__ import annotations

import datetime
import json
import os
import re

from .schema import DB_MAPPING_NOTES, ROLE_MAP


def slugify(text: str, sep: str = "_") -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"[^\w]+", sep, text, flags=re.UNICODE).strip(sep)
    return re.sub(re.escape(sep) + "{2,}", sep, text)


def product_slug(product) -> str:
    return slugify(product.title) or f"product_{product.id[:6]}"


def source_key(supplier: str, product, part: dict, index: int) -> str:
    """Deterministic catalog_parts.source_key: supplier:product:variant."""
    variant = part.get("part_number") or "-".join(
        str(v) for v in (part.get("attributes") or {}).values()
    )
    return ":".join([
        slugify(supplier, "-") or "supplier",
        slugify(product.title, "-") or product.id[:6],
        slugify(variant, "-") or f"variant-{index + 1}",
    ])


def write_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def build_metadata(project, product, annotations: list) -> dict:
    assets, tables, texts = [], [], []
    for ann in annotations:
        role = ROLE_MAP.get(ann.role)
        if role is None:
            continue
        base = {
            "annotation_id": ann.id,
            "kind": ann.role,
            "page": ann.page + 1,
            "region": [round(v, 2) for v in ann.rect],
            "selection": ann.kind,
            "label": ann.label,
        }
        res = ann.result or {}
        if role.kind == "image" and res.get("file"):
            assets.append({**base, "file": res["file"]})
        elif role.kind == "table":
            tables.append({**base,
                           "file": res.get("file"),
                           "image": res.get("image"),
                           "rows": res.get("rows"),
                           "warning": res.get("warning"),
                           "error": res.get("error")})
        elif role.kind == "text":
            texts.append({**base,
                          "file": res.get("file"),
                          "image": res.get("image"),
                          "engine": res.get("engine"),
                          "text": res.get("text", "")})

    feature_bullets = []
    for ann in annotations:
        if ann.role == "feature_list" and ann.result.get("text"):
            feature_bullets.extend(
                line.strip() for line in ann.result["text"].splitlines() if line.strip()
            )

    # Flatten {locale: {field: value}} into catalog_translations rows.
    # translatable_type/_id are filled by the Laravel importer; English is
    # NOT included here - it stays in the base product fields as the fallback.
    translations = []
    for locale in sorted(product.translations):
        for fld in sorted(product.translations[locale]):
            value = product.translations[locale][fld]
            if value and value.strip():
                translations.append({"locale": locale, "field": fld,
                                     "value": value})

    parts = []
    for i, part in enumerate(product.parts):
        pn = (part.get("part_number") or "").strip()
        parts.append({
            "part_number": pn or None,
            "part_number_source": "supplier" if pn else "none",
            "source_key": source_key(project.supplier, product, part, i),
            "attributes": part.get("attributes", {}),
        })

    # Whole source pages become assets too (kind="catalog_page"), so the
    # product detail page can show each catalog page. They're appended after
    # the cropped photos/drawings; filter on `kind` to separate them.
    page_labels = sorted({a.page + 1 for a in annotations})
    for lbl in page_labels:
        assets.append({
            "annotation_id": None,
            "kind": "catalog_page",
            "page": lbl,
            "region": None,          # whole page, not a crop
            "selection": "page",
            "label": f"Page {lbl}",
            "file": f"pages/page_{lbl}.png",
        })

    return {
        "schema_version": 1,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "supplier": project.supplier,
        "source_pdf": os.path.basename(project.pdf_path),
        "pages": page_labels,
        "pages_pdf": "pages/pages.pdf" if page_labels else None,
        "status": product.status,
        "product": {
            "title": product.title,
            "category_path": product.category_path or None,
            "description": product.description or None,
            "source_url": product.source_url or None,
            "external_id": product.external_id or None,
            "notes": product.notes or None,
        },
        "features": product.features,
        "feature_bullets": feature_bullets,
        "parts": parts,
        "translations": translations,   # -> catalog_translations rows
        "assets": assets,
        "tables": tables,
        "texts": texts,
        "db_mapping": DB_MAPPING_NOTES,
    }


def write_manifest(project, out_root: str) -> str:
    """One file the Laravel importer can consume for the whole PDF."""
    products = []
    for product in project.products:
        anns = project.annotations_for_product(product.id)
        if not anns:
            continue
        slug = product_slug(product)
        products.append({
            "slug": slug,
            "dir": slug,
            "status": product.status,
            "metadata": build_metadata(project, product, anns),
        })
    path = os.path.join(out_root, "import_manifest.json")
    write_json(path, {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "supplier": project.supplier,
        "source_pdf": os.path.abspath(project.pdf_path),
        "product_count": len(products),
        "products": products,
    })
    return path
