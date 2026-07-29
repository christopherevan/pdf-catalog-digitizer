"""Pure table -> database-shape mapping.

Turns an extracted table (list of row lists) into either:
  - product-level features (name/value pairs -> catalog_product_features), or
  - per-SKU parts (header row = attribute group names -> catalog_parts +
    catalog_part_attributes).

Kept free of any UI so it is testable and reusable by a future batch importer.
"""

from __future__ import annotations


def normalize(rows: list) -> list:
    """None -> "", collapse internal newlines, strip, pad ragged rows."""
    cleaned = []
    width = max((len(r) for r in rows), default=0)
    for row in rows:
        cells = [(" ".join(str(c).split()) if c is not None else "") for c in row]
        cells += [""] * (width - len(cells))
        cleaned.append(cells)
    return cleaned


def transpose(rows: list) -> list:
    rows = normalize(rows)
    if not rows:
        return []
    return [list(col) for col in zip(*rows)]


def table_to_features(rows: list, name_col: int = 0, value_col: int = 1,
                      skip_first_row: bool = False) -> list:
    """2-column style table -> [{"name": ..., "value": ...}].

    Typical source: the spec list at the top of a catalog page
    (Pitch: 25,4 mm / 1 inch, Belt Surface: Close, ...).
    """
    rows = normalize(rows)
    if skip_first_row:
        rows = rows[1:]
    out = []
    for row in rows:
        if name_col >= len(row):
            continue
        name = row[name_col].strip().rstrip(":")
        value = row[value_col].strip() if value_col < len(row) else ""
        if name:
            out.append({"name": name, "value": value})
    return out


def table_to_parts(rows: list, part_number_col: int | None = None) -> list:
    """Header-row table -> [{"part_number": ..., "attributes": {...}}].

    Row 0 supplies the attribute group names (Width, Material, ...); every
    following row becomes one part. Transpose first when the source table has
    attributes as rows and variants as columns (the common "Technical
    Information" layout).
    """
    rows = normalize(rows)
    if len(rows) < 2:
        return []
    headers = rows[0]
    parts = []
    for row in rows[1:]:
        if not any(c.strip() for c in row):
            continue
        part_number = ""
        attributes = {}
        for idx, cell in enumerate(row):
            if part_number_col is not None and idx == part_number_col:
                part_number = cell.strip()
                continue
            name = headers[idx].strip() if idx < len(headers) else ""
            if name and cell.strip():
                attributes[name] = cell.strip()
        if attributes or part_number:
            parts.append({"part_number": part_number, "attributes": attributes})
    return parts


def merge_features(existing: list, new: list) -> list:
    """Merge by feature name: update value if the name exists, append if not.
    Mirrors the catalog_product_features (product_id, feature_id) primary key,
    which allows exactly one value per feature."""
    by_name = {f["name"]: f for f in existing}
    for feat in new:
        if feat["name"] in by_name:
            by_name[feat["name"]]["value"] = feat["value"]
        else:
            existing.append(dict(feat))
    return existing
