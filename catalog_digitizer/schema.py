"""Database-aware annotation roles.

Mirrors the Laravel migration 2026_07_19_000515_create_catalog_tables.php.
Each annotation role knows where its data lands in the catalog schema, which
export subfolder its binary output goes to, and how it is processed.

The two table roles deliberately map to the two separate EAV branches of the
schema:

  spec_table       -> catalog_features + catalog_product_features
                      (product-level specs shared by every part: Pitch,
                      Belt Surface, Approvals ...)
  dimension_table  -> catalog_parts + catalog_attribute_groups +
                      catalog_part_attributes
                      (per-SKU values that vary between part numbers:
                      Width, Material, Bore ...)

Either kind of extracted table can still be sent to either branch from the
import dialog - the role is the default, not a cage.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Role:
    key: str
    label: str
    kind: str          # "image" | "table" | "text"
    folder: str | None  # export subfolder for binary assets (None = ocr/)
    color: str         # outline color in the viewer
    db_target: str     # where this ends up in the catalog schema


ROLES: list[Role] = [
    Role("product_image", "Product Image", "image", "images",
         "#1f77d0", "catalog_products.assets[] (kind=photo)"),
    Role("technical_drawing", "Technical Drawing", "image", "drawings",
         "#7048c8", "catalog_products.assets[] (kind=drawing)"),
    Role("spec_table", "Specification Table", "table", "tables",
         "#d02f2f", "catalog_features + catalog_product_features"),
    Role("dimension_table", "Dimension Table", "table", "tables",
         "#d07a1f", "catalog_parts + catalog_part_attributes"),
    Role("title", "Title", "text", None,
         "#159a5b", "catalog_products.title"),
    Role("description", "Description", "text", None,
         "#2a9d8f", "catalog_products.description"),
    Role("feature_list", "Feature List", "text", None,
         "#5c8a00", "metadata.feature_bullets (marketing copy)"),
    Role("certifications", "Certifications", "text", None,
         "#9a7b15", "catalog_product_features (feature=Approved)"),
]

ROLE_MAP: dict[str, Role] = {r.key: r for r in ROLES}

# Base file name used for the first asset of a role, matching the target
# export layout (images/hero.png, tables/technical.csv, ...).
ROLE_BASENAME = {
    "product_image": "hero",
    "technical_drawing": "drawing",
    "spec_table": "technical",
    "dimension_table": "dimensions",
    "title": "title",
    "description": "description",
    "feature_list": "features",
    "certifications": "certifications",
}

# Second and later product images are "alternate", like the target layout.
SECONDARY_BASENAME = {"product_image": "alternate"}

# Static description of the export -> database mapping, embedded in every
# metadata.json so the Laravel importer (and future-you) can see the intent.
DB_MAPPING_NOTES = {
    "product.title": "catalog_products.title",
    "product.description": "catalog_products.description",
    "product.category_path": "catalog_products.category_path (raw breadcrumb; resolved via catalog_category_type_map)",
    "product.source_url": "catalog_products.source_url",
    "product.external_id": "catalog_products.external_id",
    "features[]": "catalog_features (per supplier, by name) + catalog_product_features.value",
    "parts[].part_number": "catalog_parts.part_number (part_number_source=supplier|none)",
    "parts[].source_key": "catalog_parts.source_key (deterministic: supplier:product:variant)",
    "parts[].attributes{}": "catalog_attribute_groups (per supplier, by name) + catalog_part_attributes.value",
    "assets[]": "catalog_products.assets JSON column (kind: product_image | technical_drawing | catalog_page)",
    "assets[].catalog_page": "whole source page image (pages/page_N.png) for the product detail page; full set also in pages/pages.pdf",
    "translations[]": "catalog_translations (locale, field, value); morph target = the product. English omitted (base-table fallback).",
}
