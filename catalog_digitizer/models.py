"""Project data model.

Plain dataclasses serialized to a JSON project file (*.catproj.json) so a
project can be inspected, diffed, or post-processed outside the app.

All annotation geometry is stored in PDF points (1/72 inch, origin at the
page's top-left, y growing downward) so it is independent of any render
resolution and maps 1:1 onto both PyMuPDF and pdfplumber coordinates.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field

PROJECT_VERSION = 1
PROJECT_SUFFIX = ".catproj.json"

STATUS_PENDING = "pending"        # product exists, nothing annotated yet
STATUS_ANNOTATED = "annotated"    # has at least one annotation
STATUS_PROCESSED = "processed"    # pipeline has run, output on disk
STATUS_COMPLETE = "complete"      # reviewed and signed off by the user
STATUSES = [STATUS_PENDING, STATUS_ANNOTATED, STATUS_PROCESSED, STATUS_COMPLETE]

DEFAULT_SETTINGS = {
    "crop_dpi": 300,          # render resolution for image crops and OCR
    "max_size": 1200,         # output image max dimension (px)
    "square_canvas": True,    # pad images onto a uniform white square
    "image_format": "png",    # png | jpeg
    "jpeg_quality": 92,
    "trim_threshold": 247,    # gray value above which a pixel counts as white
    "trim_padding": 8,        # px of margin kept around the trimmed content
    "ocr_engine": "auto",     # auto | text-only | paddleocr | rapidocr | tesseract
    # "ocr"    = read tables/text from rendered pixels (immune to broken
    #            fonts and text-layer artifacts; one OCR pass per region)
    # "hybrid" = exact text layer where fonts are healthy, OCR recovery
    #            only where needed (best fidelity on clean PDFs)
    "extraction_mode": "ocr",
    # Save the whole source page(s) each product spans into pages/ :
    # a rendered PNG per page plus an exact vector pages.pdf.
    "export_full_pages": True,
    "page_image_dpi": 150,
    # Deterministic glued-word repair ("Standardbelt" -> "Standard belt").
    # Inserts spaces only, so it cannot alter data; runs independently of the
    # LLM stage. protected_words are brand/compound terms never to split.
    "auto_spacing_fix": True,
    "protected_words": [],
    # ---- optional local-LLM stage (Ollama) ----
    "llm_enabled": False,          # off unless the user turns it on
    "llm_host": "http://localhost:11434",
    "llm_model": "qwen2.5:3b",     # fits a 2 GB GPU; use 7b if VRAM >= 6 GB
    # proofread scope: "off" | "prose" (description/title/bullets) |
    # "all" (also feature & attribute values - safe via whitespace guard)
    "llm_proofread": "prose",
    "llm_translate_locales": [],   # e.g. ["id"]; description-only, never features
}


def new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class Annotation:
    """One selected region on one page, owned by a product."""

    product_id: str = ""
    page: int = 0                    # 0-based
    kind: str = "rect"               # "rect" | "lasso"
    rect: list = field(default_factory=list)      # [x0, y0, x1, y1] PDF points
    polygon: list = field(default_factory=list)   # [[x, y], ...] for lasso
    role: str = "product_image"
    label: str = ""                  # optional user name -> output file name
    result: dict = field(default_factory=dict)    # pipeline output (files, text, rows)
    id: str = field(default_factory=new_id)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "product_id": self.product_id,
            "page": self.page,
            "kind": self.kind,
            "rect": list(self.rect),
            "polygon": [list(p) for p in self.polygon],
            "role": self.role,
            "label": self.label,
            "result": self.result,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Annotation":
        return cls(
            id=d.get("id") or new_id(),
            product_id=d.get("product_id", ""),
            page=int(d.get("page", 0)),
            kind=d.get("kind", "rect"),
            rect=[float(v) for v in d.get("rect", [0, 0, 0, 0])],
            polygon=[[float(x), float(y)] for x, y in d.get("polygon", [])],
            role=d.get("role", "product_image"),
            label=d.get("label", ""),
            result=d.get("result", {}) or {},
        )


@dataclass
class Product:
    """One catalog product; may own annotations across multiple pages."""

    title: str = ""
    category_path: str = ""          # raw breadcrumb, e.g. "Belts > Friction Top"
    description: str = ""
    source_url: str = ""
    external_id: str = ""            # supplier's own product id, if known
    notes: str = ""
    features: list = field(default_factory=list)   # [{"name": ..., "value": ...}]
    parts: list = field(default_factory=list)      # [{"part_number": ..., "attributes": {...}}]
    # {locale: {field: value}} - non-default locales only, mapping to
    # catalog_translations (English lives in the fields above as fallback).
    translations: dict = field(default_factory=dict)
    status: str = STATUS_PENDING
    id: str = field(default_factory=new_id)

    def display_title(self) -> str:
        return self.title.strip() or "(untitled)"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "category_path": self.category_path,
            "description": self.description,
            "source_url": self.source_url,
            "external_id": self.external_id,
            "notes": self.notes,
            "features": self.features,
            "parts": self.parts,
            "translations": self.translations,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Product":
        return cls(
            id=d.get("id") or new_id(),
            title=d.get("title", ""),
            category_path=d.get("category_path", ""),
            description=d.get("description", ""),
            source_url=d.get("source_url", ""),
            external_id=str(d.get("external_id", "") or ""),
            notes=d.get("notes", ""),
            features=d.get("features", []) or [],
            parts=d.get("parts", []) or [],
            translations=d.get("translations", {}) or {},
            status=d.get("status", STATUS_PENDING),
        )


@dataclass
class Project:
    pdf_path: str = ""
    supplier: str = ""
    export_dir: str = ""
    last_page: int = 0
    settings: dict = field(default_factory=lambda: dict(DEFAULT_SETTINGS))
    products: list = field(default_factory=list)      # [Product]
    annotations: list = field(default_factory=list)   # [Annotation]

    # ---- lookups ----

    def product(self, pid: str) -> Product | None:
        for p in self.products:
            if p.id == pid:
                return p
        return None

    def annotation(self, aid: str) -> Annotation | None:
        for a in self.annotations:
            if a.id == aid:
                return a
        return None

    def annotations_for_page(self, page: int) -> list:
        return [a for a in self.annotations if a.page == page]

    def annotations_for_product(self, pid: str) -> list:
        return [a for a in self.annotations if a.product_id == pid]

    def pages_for_product(self, pid: str) -> list:
        return sorted({a.page for a in self.annotations_for_product(pid)})

    # ---- mutations ----

    def add_product(self, product: Product) -> Product:
        self.products.append(product)
        return product

    def remove_product(self, pid: str) -> None:
        self.annotations = [a for a in self.annotations if a.product_id != pid]
        self.products = [p for p in self.products if p.id != pid]

    def remove_annotation(self, aid: str) -> None:
        ann = self.annotation(aid)
        self.annotations = [a for a in self.annotations if a.id != aid]
        if ann:
            self.refresh_status(ann.product_id)

    def rebuild_description(self, product) -> None:
        """product.description = all description-annotation texts, joined in
        reading order (page, then top-to-bottom, then left-to-right). The
        field is derived from the annotations, so annotating is the way to
        edit it; a stale/garbled earlier value is always replaced."""
        anns = [a for a in self.annotations_for_product(product.id)
                if a.role == "description"
                and (a.result or {}).get("text", "").strip()]
        anns.sort(key=lambda a: (a.page,
                                 a.rect[1] if a.rect else 0.0,
                                 a.rect[0] if a.rect else 0.0))
        parts = [a.result["text"].strip() for a in anns]
        if parts:
            product.description = "\n\n".join(parts)

    def refresh_status(self, pid: str) -> None:
        """Keep pending/annotated in sync; never demote processed/complete
        unless the product lost all annotations."""
        p = self.product(pid)
        if p is None:
            return
        has_anns = bool(self.annotations_for_product(pid))
        if not has_anns:
            p.status = STATUS_PENDING
        elif p.status == STATUS_PENDING:
            p.status = STATUS_ANNOTATED

    # ---- persistence ----

    def to_dict(self) -> dict:
        return {
            "version": PROJECT_VERSION,
            "pdf_path": self.pdf_path,
            "supplier": self.supplier,
            "export_dir": self.export_dir,
            "last_page": self.last_page,
            "settings": self.settings,
            "products": [p.to_dict() for p in self.products],
            "annotations": [a.to_dict() for a in self.annotations],
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Project":
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        proj = cls(
            pdf_path=d.get("pdf_path", ""),
            supplier=d.get("supplier", ""),
            export_dir=d.get("export_dir", ""),
            last_page=int(d.get("last_page", 0)),
            settings={**DEFAULT_SETTINGS, **(d.get("settings") or {})},
            products=[Product.from_dict(p) for p in d.get("products", [])],
            annotations=[Annotation.from_dict(a) for a in d.get("annotations", [])],
        )
        # Project files may move between machines; try to resolve the PDF
        # relative to the project file when the stored absolute path is stale.
        if proj.pdf_path and not os.path.isfile(proj.pdf_path):
            candidate = os.path.join(os.path.dirname(os.path.abspath(path)),
                                     os.path.basename(proj.pdf_path))
            if os.path.isfile(candidate):
                proj.pdf_path = candidate
        return proj

    def default_export_dir(self) -> str:
        base, _ = os.path.splitext(self.pdf_path)
        return base + "_export"
