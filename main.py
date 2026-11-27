"""Catalog Digitizer entry point (GUI + headless CLI automation).

GUI mode:
    python main.py [catalog.pdf | project.catproj.json]

Headless batch mode (auto-detect products & annotations, optionally export):
    python main.py catalog.pdf --auto [--pages 16-50] [--supplier Modutech]
                               [--save-project out.catproj.json]
                               [--process] [--export-dir out_export]
"""

from __future__ import annotations

import argparse
import os
import sys


def _run_headless(args: argparse.Namespace) -> int:
    from catalog_digitizer.export import write_manifest
    from catalog_digitizer.models import PROJECT_SUFFIX, Project
    from catalog_digitizer.pdfcompat import fitz
    from catalog_digitizer.processing import batch
    from catalog_digitizer.processing.pipeline import process_product

    path = args.input
    if not path or not os.path.isfile(path):
        print(f"error: file not found: {path}", file=sys.stderr)
        return 2

    if path.endswith(PROJECT_SUFFIX) or path.endswith(".json"):
        project = Project.load(path)
        pdf_path = project.pdf_path
    else:
        pdf_path = path
        project = Project(pdf_path=pdf_path, supplier=args.supplier or "")

    if args.profile:
        project.import_profile(args.profile)
    if args.supplier:
        project.supplier = args.supplier
    if args.export_dir:
        project.export_dir = args.export_dir

    doc = fitz.open(pdf_path)
    page_count = doc.page_count
    doc.close()

    pages = batch.parse_page_spec(args.pages, page_count)
    if args.auto:
        project, stats = batch.auto_populate_project(
            pdf_path,
            project=project,
            pages=pages,
            supplier=project.supplier,
            progress=lambda i, n, m: print(f"[{i + 1}/{n}] {m}", flush=True),
        )
        print(
            f"Auto-detected {stats['products_created']} product(s) and "
            f"{stats['annotations_created']} annotation(s) across "
            f"{stats['product_pages']} product page(s) "
            f"({stats['pages_skipped']} non-product page(s) skipped)."
        )

    save_path = args.save_project
    if not save_path and args.auto:
        base, _ = os.path.splitext(pdf_path)
        save_path = base + ".auto" + PROJECT_SUFFIX
    if save_path:
        project.save(save_path)
        print(f"Saved project: {save_path}")

    if args.process:
        out_root = project.export_dir or project.default_export_dir()
        project.export_dir = out_root
        os.makedirs(out_root, exist_ok=True)
        pids = [p.id for p in project.products
                if project.annotations_for_product(p.id)]
        doc = fitz.open(project.pdf_path)
        try:
            for idx, pid in enumerate(pids):
                prod = project.product(pid)
                print(f"[{idx + 1}/{len(pids)}] Processing {prod.display_title()}…",
                      flush=True)
                process_product(project, prod, out_root, doc=doc)
        finally:
            doc.close()
        manifest = write_manifest(project, out_root)
        if save_path:
            project.save(save_path)
        print(f"Export complete: {out_root}\nManifest: {manifest}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("input", nargs="?", default=None,
                        help="PDF file or .catproj.json project to open")
    parser.add_argument("--auto", action="store_true",
                        help="Headless mode: auto-detect products & annotations")
    parser.add_argument("--process", action="store_true",
                        help="Headless mode: run extraction/export pipeline")
    parser.add_argument("--pages", default=None,
                        help="1-based page range for --auto (e.g. '16-50')")
    parser.add_argument("--supplier", default="",
                        help="Supplier name for headless runs")
    parser.add_argument("--profile", default=None,
                        help="Load a reusable Supplier Profile JSON (*.profile.json)")
    parser.add_argument("--save-project", default=None,
                        help="Output .catproj.json path for --auto")
    parser.add_argument("--export-dir", default=None,
                        help="Output export directory for --process")

    # Parse known args so Qt flags (-platform offscreen, etc.) still pass through
    args, qt_rest = parser.parse_known_args()
    if args.auto or args.process:
        return _run_headless(args)

    from PySide6.QtWidgets import QApplication
    from catalog_digitizer.models import PROJECT_SUFFIX, Project
    from catalog_digitizer.ui.main_window import MainWindow

    app = QApplication([sys.argv[0]] + qt_rest)
    app.setApplicationName("Catalog Digitizer")
    app.setOrganizationName("pdf-catalog-digitizer")
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    if args.input:
        arg = args.input
        if arg.endswith(PROJECT_SUFFIX) or arg.endswith(".json"):
            project = Project.load(arg)
            window._load_pdf(project.pdf_path, project, arg)
        elif arg.lower().endswith(".pdf"):
            window._load_pdf(arg)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
