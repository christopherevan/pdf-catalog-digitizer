"""Pure table -> database-shape mapping.

Turns an extracted table (list of row lists) into either:
  - product-level features (name/value pairs -> catalog_product_features), or
  - per-SKU parts (header row = attribute group names -> catalog_parts +
    catalog_part_attributes).

Kept free of any UI so it is testable and reusable by a future batch importer.
"""

from __future__ import annotations


import re

_UNIT_HINT_RE = re.compile(
    r"^(?:mm|cm|m|in|inch|inches|ft|kg|g|lb|lbs|oz|n|kn|mpa|psi|bar|"
    r"°?c|°?f|k|%|rpm|hz|v|a|w|kw|min|max|nom|avg|std|"
    r"[a-z°%]+/[a-z0-9²³]+)$",
    re.IGNORECASE,
)


def normalize(rows: list, preserve_newlines: bool = True) -> list:
    """None -> "", normalize spacing (preserving intentional vertical
    linebreaks inside stacked cells by default), strip, pad ragged rows."""
    cleaned = []
    width = max((len(r) for r in rows), default=0)
    for row in rows:
        cells = []
        for c in row:
            if c is None:
                cells.append("")
            elif preserve_newlines:
                lines = [" ".join(line.split()) for line in str(c).splitlines()]
                cells.append("\n".join(line for line in lines if line))
            else:
                cells.append(" ".join(str(c).split()))
        cells += [""] * (width - len(cells))
        cleaned.append(cells)
    return cleaned


def _looks_numeric(cell: str) -> bool:
    s = cell.strip()
    if not s:
        return False
    digits = sum(1 for ch in s if ch.isdigit())
    return digits > 0 and digits / len(s) >= 0.35


def _looks_unit(cell: str) -> bool:
    s = cell.strip().strip("()[]")
    return bool(s) and len(s) <= 14 and bool(_UNIT_HINT_RE.match(s))


def detect_header_rows(rows: list) -> int:
    """Detect whether a table has a 2-row grouped/nested header (SPARTAN
    pseudo-column parent/child pattern).

    Returns 2 when row 0 acts as a sparse parent header spanning child
    sub-headers in row 1 (for example: ["", "Strength", "", "Weight"] above
    ["Material", "N/mm", "lb/ft", "kg/m2"]), otherwise returns 1 (or 0 for
    empty tables).
    """
    rows = normalize(rows)
    if len(rows) < 3 or len(rows[0]) < 2:
        return 1 if rows else 0

    r0, r1, r2 = rows[0], rows[1], rows[2]
    n0 = sum(1 for c in r0 if c)
    n1 = sum(1 for c in r1 if c)
    if n0 == 0 or n1 == 0:
        return 1

    # Row 1 should look like headers/units, not numeric data rows.
    r1_num = sum(1 for c in r1 if _looks_numeric(c))
    if r1_num >= max(2, n1 * 0.5):
        return 1

    # Strong signal 1: row 0 is strictly sparser than row 1 (merged parent
    # headers leave blank cells over their child columns).
    sparse_parent = n0 < n1 and n0 >= 1

    # Strong signal 2: row 1 contains unit/qualifier tokens ("mm", "°C",
    # "N/mm", "lb/ft", "Min", "Max") while row 2 contains numeric values.
    r1_units = sum(1 for c in r1 if _looks_unit(c))
    r2_num = sum(1 for c in r2 if _looks_numeric(c))
    unit_subrow = r1_units >= 2 and r2_num >= 1

    if sparse_parent and (unit_subrow or r2_num >= 1 or n1 - n0 >= 1):
        # Guard against a 2-column key/value table where row 0 just happened
        # to have an empty value cell.
        if len(r0) >= 3 or unit_subrow:
            return 2
    if unit_subrow:
        return 2
    return 1


def flatten_headers(rows: list, header_rows: int | None = None) -> list:
    """Flatten multi-row grouped headers into a single header row.

    Propagates parent header labels across empty sibling columns (pseudo-
    column span) and combines parent + child into a clean attribute name:
      parent="Strength", child="N/mm"  -> "Strength (N/mm)"
      parent="Belt",     child="Width" -> "Belt - Width"
    """
    rows = normalize(rows)
    if not rows:
        return []
    n_hdr = detect_header_rows(rows) if header_rows is None else int(header_rows)
    if n_hdr <= 1 or len(rows) < n_hdr:
        return rows

    ncols = len(rows[0])
    # Propagate sparse parent cells rightward across empty columns (only for
    # columns after the first non-empty parent cell, so a leading blank over
    # "Material" stays blank).
    hdr_block = [[" ".join(c.split()) for c in r] for r in rows[:n_hdr]]
    for ri in range(n_hdr - 1):
        last = ""
        for ci in range(ncols):
            if hdr_block[ri][ci]:
                last = hdr_block[ri][ci]
            elif last and any(hdr_block[sub][ci] for sub in range(ri + 1, n_hdr)):
                hdr_block[ri][ci] = last

    merged = []
    for ci in range(ncols):
        parts = []
        for ri in range(n_hdr):
            val = hdr_block[ri][ci].strip()
            if val and (not parts or val.lower() != parts[-1].lower()):
                parts.append(val)
        if not parts:
            merged.append("")
        elif len(parts) == 1:
            merged.append(parts[0])
        elif _looks_unit(parts[-1]):
            merged.append(f"{' - '.join(parts[:-1])} ({parts[-1].strip('()')})")
        else:
            merged.append(" - ".join(parts))

    return [merged] + rows[n_hdr:]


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
        name = " ".join(row[name_col].split()).rstrip(":")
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
    headers = [" ".join(h.split()) for h in rows[0]]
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
