"""Catalog Digitizer entry point.

    python main.py [catalog.pdf | project.catproj.json]
"""

import sys

from PySide6.QtWidgets import QApplication

from catalog_digitizer.models import PROJECT_SUFFIX, Project
from catalog_digitizer.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Catalog Digitizer")
    app.setOrganizationName("pdf-catalog-digitizer")
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg.endswith(PROJECT_SUFFIX) or arg.endswith(".json"):
            project = Project.load(arg)
            window._load_pdf(project.pdf_path, project, arg)
        elif arg.lower().endswith(".pdf"):
            window._load_pdf(arg)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
