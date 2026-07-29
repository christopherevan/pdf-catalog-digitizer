"""Repair glued-word spacing in an ALREADY exported catalog folder.

Fixes OCR text that came out as "Standardbelt" / "Pleasecontactwith..." in
metadata.json, import_manifest.json and the ocr/*.txt files - without
re-running OCR or the LLM. The repair is dictionary-based and inserts only
spaces, so no digit, unit or code can change (verified per field).

Usage:
    python tools/fix_export_spacing.py <export_dir>
    python tools/fix_export_spacing.py <export_dir> --dry-run
    python tools/fix_export_spacing.py <export_dir> --all
    python tools/fix_export_spacing.py <export_dir> --no-backup --skip-txt

    <export_dir>   the folder holding import_manifest.json and the per-product
                   folders (e.g. 2025_Modutech_Catalog_export)
    --dry-run      report what would change, write nothing
    --all          also repair feature values and part attributes
                   (safe - whitespace only - but off by default)
    --no-backup    don't leave .bak copies
    --skip-txt     leave ocr/*.txt files alone
    --protect W,X  extra words that must never be split (brand terms)

Translations are deliberately left untouched: the segmenter uses an English
dictionary and would mangle non-English text.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catalog_digitizer.processing import textfix  # noqa: E402


class Stats:
    def __init__(self):
        self.fields = 0
        self.files = 0
        self.repairs = Counter()      # "before -> after" -> times applied
        self.contexts = []            # a few full-sentence before/after pairs

    def note(self, where: str, before: str, after: str, protect: set):
        self.fields += 1
        for change in textfix.spacing_changes(before, protect):
            self.repairs[change] += 1
        if len(self.contexts) < 4:
            self.contexts.append((where,) + _diff_window(before, after))


def _diff_window(before: str, after: str, pad: int = 34) -> tuple:
    """Show the region around the FIRST difference, not the first N chars -
    otherwise long fields look identical in the report."""
    b = " ".join(before.split())
    a = " ".join(after.split())
    i = 0
    while i < min(len(b), len(a)) and b[i] == a[i]:
        i += 1
    start = max(0, i - pad)
    lead = "..." if start > 0 else ""
    return (lead + b[start:i + pad] + ("..." if i + pad < len(b) else ""),
            lead + a[start:i + pad] + ("..." if i + pad < len(a) else ""))


def fix_text(value, protect, stats, where):
    if not isinstance(value, str) or not value.strip():
        return value, False
    fixed, changed = textfix.repair_spacing(value, protect)
    if changed:
        stats.note(where, value, fixed, protect)
    return fixed, changed


def repair_metadata(meta: dict, protect: set, scope: str, stats: Stats,
                    label: str) -> int:
    """Repair the text fields of one metadata dict in place. Returns count."""
    n = 0
    product = meta.get("product") or {}
    for key in ("title", "description", "notes"):
        product[key], ch = fix_text(product.get(key), protect, stats,
                                    f"{label} product.{key}")
        n += ch

    bullets = meta.get("feature_bullets")
    if isinstance(bullets, list):
        for i, b in enumerate(bullets):
            bullets[i], ch = fix_text(b, protect, stats,
                                      f"{label} feature_bullets[{i}]")
            n += ch

    for i, t in enumerate(meta.get("texts") or []):
        if isinstance(t, dict):
            t["text"], ch = fix_text(t.get("text"), protect, stats,
                                     f"{label} texts[{i}]")
            n += ch

    if scope == "all":
        for i, f in enumerate(meta.get("features") or []):
            if isinstance(f, dict):
                f["value"], ch = fix_text(f.get("value"), protect, stats,
                                          f"{label} features[{i}]")
                n += ch
        for i, p in enumerate(meta.get("parts") or []):
            attrs = (p or {}).get("attributes") or {}
            for k in list(attrs):
                attrs[k], ch = fix_text(attrs[k], protect, stats,
                                        f"{label} parts[{i}].{k}")
                n += ch
    return n


def write_json(path: str, data: dict, backup: bool, dry: bool) -> None:
    if dry:
        return
    if backup and not os.path.exists(path + ".bak"):
        shutil.copy2(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export_dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all", action="store_true",
                    help="also repair feature values / part attributes")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--skip-txt", action="store_true")
    ap.add_argument("--protect", default="",
                    help="comma-separated extra words never to split")
    args = ap.parse_args()

    root = os.path.abspath(args.export_dir)
    if not os.path.isdir(root):
        print(f"error: not a directory: {root}")
        return 2
    if not textfix.available():
        print("error: wordninja is not installed.  pip install wordninja")
        return 2

    protect = {w.strip() for w in args.protect.split(",") if w.strip()}
    scope = "all" if args.all else "prose"
    backup = not args.no_backup
    stats = Stats()

    # ---- per-product metadata.json ----
    for name in sorted(os.listdir(root)):
        pdir = os.path.join(root, name)
        meta_path = os.path.join(pdir, "metadata.json")
        if not os.path.isfile(meta_path):
            continue
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        n = repair_metadata(meta, protect, scope, stats, name)
        if n:
            write_json(meta_path, meta, backup, args.dry_run)
            stats.files += 1

        if args.skip_txt:
            continue
        ocr_dir = os.path.join(pdir, "ocr")
        if os.path.isdir(ocr_dir):
            for txt in sorted(os.listdir(ocr_dir)):
                if not txt.endswith(".txt"):
                    continue
                tp = os.path.join(ocr_dir, txt)
                with open(tp, encoding="utf-8") as fh:
                    content = fh.read()
                fixed, changed = textfix.repair_spacing(content, protect)
                if changed:
                    if not args.dry_run:
                        if backup and not os.path.exists(tp + ".bak"):
                            shutil.copy2(tp, tp + ".bak")
                        with open(tp, "w", encoding="utf-8") as fh:
                            fh.write(fixed)
                    stats.note(f"{name} ocr/{txt}", content, fixed, protect)
                    stats.files += 1

    # ---- import_manifest.json (embeds a copy of every metadata block) ----
    man_path = os.path.join(root, "import_manifest.json")
    if os.path.isfile(man_path):
        with open(man_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
        total = 0
        for entry in manifest.get("products") or []:
            meta = entry.get("metadata")
            if isinstance(meta, dict):
                total += repair_metadata(meta, protect, scope, stats,
                                         f"manifest:{entry.get('slug', '?')}")
        if total:
            write_json(man_path, manifest, backup, args.dry_run)
            stats.files += 1
        print(f"import_manifest.json: {total} field(s) repaired")
    else:
        print("note: no import_manifest.json found at the top level")

    print(f"\n{'DRY RUN - nothing written' if args.dry_run else 'Done'}: "
          f"{stats.fields} field(s) repaired across {stats.files} file(s)")

    if stats.repairs:
        distinct = len(stats.repairs)
        print(f"\n{distinct} distinct repair(s). Review these - anything that "
              f"looks wrong can be excluded with --protect:\n")
        width = max(len(c.split(" -> ")[0]) for c in stats.repairs)
        for change, count in stats.repairs.most_common(30):
            before, after = change.split(" -> ", 1)
            print(f"  {count:5d} x  {before:<{width}}  ->  {after}")
        if distinct > 30:
            print(f"  ... and {distinct - 30} more")

    if stats.contexts:
        print("\nIn context:")
        for where, before, after in stats.contexts:
            print(f"  {where}\n    - {before}\n    + {after}")

    if not args.dry_run and backup and stats.files:
        print("\n(.bak copies written next to each modified file)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
