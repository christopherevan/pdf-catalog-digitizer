"""Main window: wires the viewer, thumbnails, review queue and product editor
into the annotate -> process -> export workflow."""

from __future__ import annotations

import os
import traceback

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QScrollArea,
    QSpinBox,
    QToolBar,
)

from .. import mapping
from ..export import write_manifest
from ..models import (
    PROJECT_SUFFIX,
    STATUS_ANNOTATED,
    STATUS_COMPLETE,
    STATUS_PENDING,
    Annotation,
    Product,
    Project,
)
from ..pdfcompat import fitz
from ..pdf_document import PdfDocument
from ..processing.layout import detect_page_objects
from ..processing.ocr import looks_garbled
from ..processing.pipeline import process_product
from ..processing.tables import extract_table
from ..schema import ROLE_MAP, ROLES
from .dialogs import AutoDetectDialog, SettingsDialog, TableImportDialog
from .pdf_view import PdfView
from .product_panel import ProductPanel
from .review_queue import ReviewQueuePanel
from .thumbnail_panel import ThumbnailPanel


class PipelineWorker(QThread):
    progress = Signal(int, int, str)   # index, total, message
    done = Signal(str)                 # export root
    failed = Signal(str)

    def __init__(self, project: Project, pids: list, out_root: str,
                 manifest: bool, parent=None):
        super().__init__(parent)
        self.project = project
        self.pids = pids
        self.out_root = out_root
        self.manifest = manifest

    def run(self) -> None:
        try:
            interrupted = False
            # One shared LLM client for the whole run (keeps the model warm).
            llm_client = None
            if self.project.settings.get("llm_enabled"):
                from ..processing import llm
                llm_client = llm.OllamaClient(
                    host=self.project.settings.get("llm_host", llm.DEFAULT_HOST),
                    model=self.project.settings.get("llm_model", llm.DEFAULT_MODEL))
            doc = fitz.open(self.project.pdf_path)
            try:
                total = len(self.pids)
                for i, pid in enumerate(self.pids):
                    if self.isInterruptionRequested():
                        interrupted = True
                        break
                    product = self.project.product(pid)
                    if product is None:
                        continue
                    self.progress.emit(i, total,
                                       f"Processing {product.display_title()} …")
                    process_product(self.project, product, self.out_root, doc=doc,
                                    progress=lambda m, i=i, t=total: self.progress.emit(i, t, m),
                                    llm_client=llm_client)
            finally:
                doc.close()
            if self.manifest and not interrupted:
                write_manifest(self.project, self.out_root)
            self.done.emit(self.out_root)
        except Exception:
            self.failed.emit(traceback.format_exc())


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Catalog Digitizer")
        self.resize(1440, 900)

        self.project: Project | None = None
        self.project_path: str | None = None
        self.doc: PdfDocument | None = None
        self.current_pid: str | None = None
        self.worker: PipelineWorker | None = None
        self._progress_dlg: QProgressDialog | None = None
        self._dirty = False

        self.view = PdfView(self)
        self.view.set_annotation_provider(self._annotations_for_page)
        self.setCentralWidget(self.view)

        self.thumbs = ThumbnailPanel(self)
        dock_thumbs = QDockWidget("Pages", self)
        dock_thumbs.setObjectName("dock_pages")
        dock_thumbs.setWidget(self.thumbs)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock_thumbs)

        self.queue = ReviewQueuePanel(self)
        dock_queue = QDockWidget("Review Queue", self)
        dock_queue.setObjectName("dock_queue")
        dock_queue.setWidget(self.queue)
        self.addDockWidget(Qt.RightDockWidgetArea, dock_queue)

        self.panel = ProductPanel(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.panel)
        dock_product = QDockWidget("Product", self)
        dock_product.setObjectName("dock_product")
        dock_product.setWidget(scroll)
        self.addDockWidget(Qt.RightDockWidgetArea, dock_product)
        self.splitDockWidget(dock_queue, dock_product, Qt.Vertical)
        self.resizeDocks([dock_queue, dock_product], [280, 620], Qt.Vertical)
        self.resizeDocks([dock_queue], [420], Qt.Horizontal)

        self._build_actions()
        self._build_toolbar()
        self._build_menus()
        self._wire_signals()
        self._update_enabled()

        self.statusBar().showMessage(
            "Open a supplier PDF to start. R = rectangle select, L = freehand "
            "lasso, P = pan. Draw on the page to attach an asset to the "
            "current product.")

    # ------------------------------------------------------------------ setup

    def _build_actions(self) -> None:
        self.act_open_pdf = QAction("Open &PDF…", self)
        self.act_open_pdf.setShortcut(QKeySequence("Ctrl+O"))
        self.act_open_project = QAction("Open Pro&ject…", self)
        self.act_open_project.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.act_save = QAction("&Save Project", self)
        self.act_save.setShortcut(QKeySequence("Ctrl+S"))
        self.act_save_as = QAction("Save Project &As…", self)
        self.act_settings = QAction("Se&ttings…", self)
        self.act_quit = QAction("&Quit", self)
        self.act_quit.setShortcut(QKeySequence("Ctrl+Q"))

        self.act_tool_pan = QAction("Pan", self)
        self.act_tool_pan.setShortcut(QKeySequence("P"))
        self.act_tool_rect = QAction("Rectangle", self)
        self.act_tool_rect.setShortcut(QKeySequence("R"))
        self.act_tool_lasso = QAction("Lasso", self)
        self.act_tool_lasso.setShortcut(QKeySequence("L"))
        group = QActionGroup(self)
        for act, tool in ((self.act_tool_pan, "pan"),
                          (self.act_tool_rect, "rect"),
                          (self.act_tool_lasso, "lasso")):
            act.setCheckable(True)
            act.setData(tool)
            group.addAction(act)
        self.act_tool_pan.setChecked(True)
        group.triggered.connect(lambda act: self.view.set_tool(act.data()))

        self.act_new_product = QAction("&New Product", self)
        self.act_new_product.setShortcut(QKeySequence("Ctrl+N"))
        self.act_auto_detect = QAction("Auto-&Detect Page", self)
        self.act_auto_detect.setShortcut(QKeySequence("Ctrl+D"))
        self.act_auto_detect.setToolTip(
            "Automatically detect tables, images, drawings, and text blocks "
            "on the current page (Ctrl+D)")
        self.act_auto_detect_tables = QAction("Auto-Detect &Tables Only", self)
        self.act_auto_detect_tables.setShortcut(QKeySequence("Ctrl+Shift+D"))
        self.act_auto_detect_batch = QAction("Auto-Detect Page &Range…", self)
        self.act_auto_detect_batch.setShortcut(QKeySequence("Ctrl+Alt+D"))
        self.act_auto_detect_batch.setToolTip(
            "Automatically detect products and annotations across a page range "
            "or the entire catalog (Ctrl+Alt+D)")
        self.act_process_current = QAction("Process Pro&duct", self)
        self.act_process_current.setShortcut(QKeySequence("Ctrl+P"))
        self.act_export_all = QAction("Process All && &Export", self)
        self.act_export_all.setShortcut(QKeySequence("Ctrl+E"))

        self.act_prev_page = QAction("Previous Page", self)
        self.act_prev_page.setShortcut(QKeySequence("PgUp"))
        self.act_next_page = QAction("Next Page", self)
        self.act_next_page.setShortcut(QKeySequence("PgDown"))
        self.act_zoom_in = QAction("Zoom In", self)
        self.act_zoom_in.setShortcuts([QKeySequence("Ctrl+="), QKeySequence("Ctrl++")])
        self.act_zoom_out = QAction("Zoom Out", self)
        self.act_zoom_out.setShortcut(QKeySequence("Ctrl+-"))
        self.act_fit_width = QAction("Fit Width", self)
        self.act_fit_width.setShortcut(QKeySequence("Ctrl+1"))
        self.act_fit_page = QAction("Fit Page", self)
        self.act_fit_page.setShortcut(QKeySequence("Ctrl+0"))

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main", self)
        tb.setObjectName("tb_main")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addAction(self.act_open_pdf)
        tb.addAction(self.act_save)
        tb.addSeparator()
        tb.addAction(self.act_tool_pan)
        tb.addAction(self.act_tool_rect)
        tb.addAction(self.act_tool_lasso)
        tb.addSeparator()
        tb.addWidget(QLabel(" Role: "))
        self.role_combo = QComboBox()
        for role in ROLES:
            self.role_combo.addItem(role.label, role.key)
        self.role_combo.setToolTip("New annotations get this role")
        tb.addWidget(self.role_combo)
        tb.addSeparator()
        tb.addAction(self.act_new_product)
        tb.addAction(self.act_auto_detect)
        tb.addAction(self.act_process_current)
        tb.addAction(self.act_export_all)
        tb.addSeparator()
        tb.addAction(self.act_prev_page)
        self.page_spin = QSpinBox()
        self.page_spin.setRange(1, 1)
        self.page_spin.valueChanged.connect(self._on_page_spin)
        tb.addWidget(self.page_spin)
        self.page_total = QLabel(" / 0 ")
        tb.addWidget(self.page_total)
        tb.addAction(self.act_next_page)
        tb.addSeparator()
        tb.addAction(self.act_zoom_out)
        tb.addAction(self.act_zoom_in)
        tb.addAction(self.act_fit_width)
        tb.addAction(self.act_fit_page)

    def _build_menus(self) -> None:
        m_file = self.menuBar().addMenu("&File")
        for act in (self.act_open_pdf, self.act_open_project, None,
                    self.act_save, self.act_save_as, None,
                    self.act_export_all, self.act_settings, None, self.act_quit):
            m_file.addSeparator() if act is None else m_file.addAction(act)
        m_edit = self.menuBar().addMenu("&Edit")
        m_edit.addAction(self.act_new_product)
        m_edit.addSeparator()
        m_edit.addAction(self.act_auto_detect)
        m_edit.addAction(self.act_auto_detect_tables)
        m_edit.addAction(self.act_auto_detect_batch)
        m_edit.addSeparator()
        m_edit.addAction(self.act_process_current)
        m_view = self.menuBar().addMenu("&View")
        for act in (self.act_prev_page, self.act_next_page, None,
                    self.act_zoom_in, self.act_zoom_out,
                    self.act_fit_width, self.act_fit_page):
            m_view.addSeparator() if act is None else m_view.addAction(act)

    def _wire_signals(self) -> None:
        self.act_open_pdf.triggered.connect(self.open_pdf_dialog)
        self.act_open_project.triggered.connect(self.open_project_dialog)
        self.act_save.triggered.connect(self.save_project)
        self.act_save_as.triggered.connect(self.save_project_as)
        self.act_settings.triggered.connect(self.open_settings)
        self.act_quit.triggered.connect(self.close)
        self.act_new_product.triggered.connect(self.create_product)
        self.act_auto_detect.triggered.connect(lambda: self.auto_detect_page())
        self.act_auto_detect_tables.triggered.connect(
            lambda: self.auto_detect_page(categories={"table"}))
        self.act_auto_detect_batch.triggered.connect(self.auto_detect_batch_dialog)
        self.act_process_current.triggered.connect(self.process_current)
        self.act_export_all.triggered.connect(self.export_all)
        self.act_prev_page.triggered.connect(lambda: self.goto_page(self.view.page - 1))
        self.act_next_page.triggered.connect(lambda: self.goto_page(self.view.page + 1))
        self.act_zoom_in.triggered.connect(self.view.zoom_in)
        self.act_zoom_out.triggered.connect(self.view.zoom_out)
        self.act_fit_width.triggered.connect(self.view.fit_width)
        self.act_fit_page.triggered.connect(self.view.fit_page)

        self.view.page_shown.connect(self._on_page_shown)
        self.view.annotation_drawn.connect(self._on_annotation_drawn)
        self.view.annotation_moved.connect(self._on_annotation_moved)
        self.view.annotation_selected.connect(self._on_view_annotation_selected)
        self.view.annotation_context_menu.connect(self._on_canvas_context_menu)
        self.view.delete_requested.connect(self._delete_annotations)

        self.thumbs.page_selected.connect(self.goto_page)

        self.queue.product_selected.connect(self._on_queue_product_selected)
        self.queue.new_product_requested.connect(self.create_product)
        self.queue.delete_product_requested.connect(self.delete_product)
        self.queue.mark_complete_requested.connect(
            lambda pid: self._set_status(pid, STATUS_COMPLETE))
        self.queue.reopen_requested.connect(self._reopen_product)

        self.panel.changed.connect(self._on_panel_changed)
        self.panel.asset_goto.connect(self.goto_annotation)
        self.panel.asset_delete.connect(lambda aid: self._delete_annotations([aid]))
        self.panel.asset_extract.connect(self._extract_table_now)
        self.panel.asset_import.connect(self._import_table)
        self.panel.asset_role_changed.connect(self._change_role)

    def _update_enabled(self) -> None:
        loaded = self.project is not None and self.doc is not None
        for act in (self.act_save, self.act_save_as, self.act_settings,
                    self.act_new_product, self.act_auto_detect,
                    self.act_auto_detect_tables, self.act_auto_detect_batch,
                    self.act_process_current,
                    self.act_export_all, self.act_prev_page, self.act_next_page,
                    self.act_zoom_in, self.act_zoom_out, self.act_fit_width,
                    self.act_fit_page, self.act_tool_rect, self.act_tool_lasso):
            act.setEnabled(loaded)

    # ------------------------------------------------------------- project io

    def open_pdf_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open supplier PDF", "",
                                              "PDF files (*.pdf)")
        if path:
            self._load_pdf(path)

    def _load_pdf(self, path: str, project: Project | None = None,
                  project_path: str | None = None) -> None:
        if not self._confirm_discard():
            return
        try:
            doc = PdfDocument(path)
        except Exception as exc:
            QMessageBox.critical(self, "Open PDF", f"Could not open PDF:\n{exc}")
            return
        if self.doc is not None:
            self.thumbs.stop()
            self.doc.close()
        self.doc = doc
        self.project = project or Project(pdf_path=doc.path)
        self.project.pdf_path = doc.path
        self.project_path = project_path
        self.current_pid = self.project.products[0].id if self.project.products else None
        self._dirty = project is None  # a brand-new project is unsaved work

        self.page_spin.blockSignals(True)
        self.page_spin.setRange(1, doc.page_count)
        self.page_spin.blockSignals(False)
        self.page_total.setText(f" / {doc.page_count} ")
        self.thumbs.load(doc.path, doc.page_count)
        self.view.set_document(doc)
        if self.project.last_page:
            self.goto_page(self.project.last_page)
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self._update_enabled()
        self._update_title()

    def open_project_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project", "", f"Catalog project (*{PROJECT_SUFFIX})")
        if not path:
            return
        try:
            project = Project.load(path)
        except Exception as exc:
            QMessageBox.critical(self, "Open project", f"Could not load project:\n{exc}")
            return
        if not os.path.isfile(project.pdf_path):
            QMessageBox.warning(self, "Open project",
                                "The project's PDF was not found:\n"
                                f"{project.pdf_path}\n\nPlease locate it.")
            pdf, _ = QFileDialog.getOpenFileName(self, "Locate PDF", "",
                                                 "PDF files (*.pdf)")
            if not pdf:
                return
            project.pdf_path = pdf
        self._load_pdf(project.pdf_path, project, path)

    def save_project(self) -> None:
        if self.project is None:
            return
        if not self.project_path:
            self.save_project_as()
            return
        self.project.last_page = self.view.page
        try:
            self.project.save(self.project_path)
        except Exception as exc:
            QMessageBox.critical(self, "Save project", f"Could not save:\n{exc}")
            return
        self._dirty = False
        self._update_title()
        self.statusBar().showMessage(f"Saved {self.project_path}", 4000)

    def save_project_as(self) -> None:
        if self.project is None:
            return
        base, _ = os.path.splitext(self.project.pdf_path)
        default = base + PROJECT_SUFFIX
        path, _ = QFileDialog.getSaveFileName(
            self, "Save project", default, f"Catalog project (*{PROJECT_SUFFIX})")
        if not path:
            return
        if not path.endswith(PROJECT_SUFFIX) and not path.endswith(".json"):
            path += PROJECT_SUFFIX
        self.project_path = path
        self.save_project()

    def open_settings(self) -> None:
        if self.project is None:
            return
        if SettingsDialog.edit(self, self.project):
            self._set_dirty()

    def _confirm_discard(self) -> bool:
        if not self._dirty or self.project is None:
            return True
        ret = QMessageBox.question(
            self, "Unsaved changes", "Save the current project first?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if ret == QMessageBox.Save:
            self.save_project()
            return not self._dirty
        return ret == QMessageBox.Discard

    def closeEvent(self, event) -> None:
        if not self._confirm_discard():
            event.ignore()
            return
        self.thumbs.stop()
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait(5000)
        if self.doc is not None:
            self.doc.close()
        event.accept()

    def _set_dirty(self, value: bool = True) -> None:
        self._dirty = value
        self._update_title()

    def _update_title(self) -> None:
        title = "Catalog Digitizer"
        if self.project is not None:
            name = os.path.basename(self.project.pdf_path)
            title = f"{name}{' *' if self._dirty else ''} - Catalog Digitizer"
        self.setWindowTitle(title)

    # ------------------------------------------------------------- navigation

    def goto_page(self, n: int) -> None:
        if self.doc is not None:
            self.view.show_page(n)

    def _on_page_shown(self, n: int) -> None:
        self.thumbs.set_current_page(n)
        self.page_spin.blockSignals(True)
        self.page_spin.setValue(n + 1)
        self.page_spin.blockSignals(False)
        if self.project is not None:
            self.project.last_page = n

    def _on_page_spin(self, value: int) -> None:
        self.goto_page(value - 1)

    def goto_annotation(self, aid: str) -> None:
        ann = self.project.annotation(aid) if self.project else None
        if ann is None:
            return
        if self.view.page != ann.page:
            self.goto_page(ann.page)
        self.view.select_annotation(aid)

    # ------------------------------------------------------------ annotations

    def _annotations_for_page(self, page: int) -> list:
        return self.project.annotations_for_page(page) if self.project else []

    def _ensure_current_product(self) -> str | None:
        if self.project is None:
            return None
        if self.current_pid and self.project.product(self.current_pid):
            return self.current_pid
        return self.create_product()

    def create_product(self) -> str | None:
        if self.project is None:
            return None
        title, ok = QInputDialog.getText(
            self, "New product",
            "Product title (leave empty to autofill from a Title annotation):")
        if not ok:
            return None
        product = self.project.add_product(Product(title=title.strip()))
        self.current_pid = product.id
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self._set_dirty()
        return product.id

    def delete_product(self, pid: str) -> None:
        product = self.project.product(pid) if self.project else None
        if product is None:
            return
        n = len(self.project.annotations_for_product(pid))
        ret = QMessageBox.question(
            self, "Delete product",
            f"Delete “{product.display_title()}” and its {n} annotation(s)?")
        if ret != QMessageBox.Yes:
            return
        self.project.remove_product(pid)
        if self.current_pid == pid:
            self.current_pid = None
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self.view.refresh_annotations()
        self._set_dirty()

    def _append_annotation(self, pid: str, kind: str, page: int, rect: list,
                           polygon: list, role: str) -> Annotation:
        """Append one annotation and perform instant text-layer autofill."""
        ann = Annotation(product_id=pid, page=page, kind=kind, rect=rect,
                         polygon=polygon, role=role)
        self.project.annotations.append(ann)
        self.project.refresh_status(pid)

        # Instant autofill preview from the PDF text layer. Garbled lines
        # (broken embedded fonts) are dropped here; processing replaces this
        # preview with the real OCR result.
        product = self.project.product(pid)
        if ROLE_MAP[role].kind == "text" and self.doc is not None:
            text = self.doc.quick_text(page, rect)
            clean = "\n".join(line for line in text.splitlines()
                              if line.strip() and not looks_garbled(line))
            if clean:
                ann.result = {"text": clean, "engine": "pdf-text"}
                if role == "title" and not product.title.strip():
                    product.title = " ".join(clean.splitlines()[0].split())[:200]
            if role == "description":
                self.project.rebuild_description(product)
        return ann

    def _on_annotation_drawn(self, kind: str, page: int, rect: list,
                             polygon: list) -> None:
        pid = self._ensure_current_product()
        if pid is None:
            return
        role = self.role_combo.currentData()
        self._append_annotation(pid, kind, page, rect, polygon, role)
        product = self.project.product(pid)
        self.view.refresh_annotations()
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self._set_dirty()
        self.statusBar().showMessage(
            f"Added {ROLE_MAP[role].label} to {product.display_title()} "
            f"(page {page + 1})", 4000)

    def _on_annotation_moved(self, aid: str, rect: list) -> None:
        ann = self.project.annotation(aid) if self.project else None
        if ann is None:
            return
        ann.rect = list(rect)
        ann.result = {}  # clear stale crop/table/text result
        product = self.project.product(ann.product_id)
        role = ROLE_MAP.get(ann.role)
        if role and role.kind == "text" and self.doc is not None and product is not None:
            text = self.doc.quick_text(ann.page, rect)
            clean = "\n".join(line for line in text.splitlines()
                              if line.strip() and not looks_garbled(line))
            if clean:
                ann.result = {"text": clean, "engine": "pdf-text"}
                if ann.role == "title":
                    product.title = " ".join(clean.splitlines()[0].split())[:200]
            if ann.role == "description":
                self.project.rebuild_description(product)
        self.view.refresh_annotations()
        self.view.select_annotation(aid)
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self._set_dirty()
        self.statusBar().showMessage(
            f"Adjusted {role.label if role else ann.role} bounds", 3000)

    def apply_detected_regions(self, page: int, regions: list,
                               create_new_product: bool = False) -> list:
        """Attach detected regions as annotations on `page` (UI & test entry)."""
        if self.project is None or not regions:
            return []
        if create_new_product or not (self.current_pid
                                      and self.project.product(self.current_pid)):
            product = self.project.add_product(Product())
            self.current_pid = product.id
        pid = self.current_pid
        added = [
            self._append_annotation(pid, "rect", page, list(reg.rect), [], reg.role)
            for reg in regions
            if reg.role in ROLE_MAP
        ]
        self.view.refresh_annotations()
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self._set_dirty()
        return added

    def auto_detect_page(self, categories: set[str] | None = None) -> None:
        """Run SPARTAN-inspired layout detection on the current page and let
        the user review/accept the proposed boxes."""
        if self.project is None or self.doc is None:
            return
        page = self.view.page
        existing = [a.rect for a in self.project.annotations_for_page(page)]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            regions = detect_page_objects(
                self.project.pdf_path, page, doc=self.doc.doc,
                existing_rects=existing, categories=categories,
                skip_table_patterns=self.project.settings.get("skip_table_patterns"))
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Auto-Detect Page",
                                f"Detection failed:\n{exc}")
            return
        QApplication.restoreOverrideCursor()

        if not regions:
            self.statusBar().showMessage(
                f"No new objects detected on page {page + 1}.", 5000)
            return

        self.view.set_preview_regions(regions)
        cur_prod = (self.project.product(self.current_pid)
                    if self.current_pid else None)
        has_prod = cur_prod is not None
        # Smart workflow default: when flipping to a fresh catalog page that has
        # its own Title while the active product already belongs to other
        # page(s), default to creating a new product so pages don't pile into
        # one product by accident.
        default_new = not has_prod
        if cur_prod is not None:
            prod_pages = self.project.pages_for_product(cur_prod.id)
            found_titles = [r for r in regions if r.role == "title"]
            if prod_pages and page not in prod_pages and found_titles:
                new_t = (found_titles[0].summary or "").strip().lower()
                cur_t = cur_prod.title.strip().lower()
                if not cur_t or new_t != cur_t:
                    default_new = True

        dlg = AutoDetectDialog(
            regions, has_current_product=has_prod,
            default_new_product=default_new, parent=self)
        dlg.selection_changed.connect(self.view.set_preview_regions)
        try:
            accepted = dlg.exec() == AutoDetectDialog.Accepted
        finally:
            self.view.set_preview_regions([])

        if not accepted or not dlg.selected_regions:
            return

        added = self.apply_detected_regions(
            page, dlg.selected_regions,
            create_new_product=dlg.create_new_product)
        product = self.project.product(self.current_pid)
        self.statusBar().showMessage(
            f"Auto-detected {len(added)} annotation(s) on page {page + 1} "
            f"for {product.display_title()}", 6000)

    def auto_detect_batch_dialog(self) -> None:
        """Auto-detect products and annotations across a page range or whole PDF."""
        if self.project is None or self.doc is None:
            return
        from ..processing import batch
        default_spec = f"1-{self.doc.page_count}"
        spec, ok = QInputDialog.getText(
            self,
            "Auto-Detect Page Range",
            "Pages to auto-digitize (e.g. '1-244' or '16-40, 74-75'):\n"
            "Covers, TOCs, and blank dividers are skipped automatically;\n"
            "2-page product spreads are grouped into single products.",
            text=default_spec,
        )
        if not ok or not spec.strip():
            return
        try:
            pages = batch.parse_page_spec(spec, self.doc.page_count)
        except ValueError as exc:
            QMessageBox.warning(self, "Auto-Detect Page Range",
                                f"Invalid page range:\n{exc}")
            return
        if not pages:
            return

        dlg = QProgressDialog("Scanning pages…", "Cancel", 0, len(pages), self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        canceled = False

        def _prog(i: int, total: int, msg: str) -> None:
            nonlocal canceled
            dlg.setMaximum(total)
            dlg.setValue(i)
            dlg.setLabelText(msg)
            QApplication.processEvents()
            if dlg.wasCanceled():
                canceled = True
                raise InterruptedError("Canceled by user")

        try:
            _proj, stats = batch.auto_populate_project(
                self.project.pdf_path,
                project=self.project,
                pages=pages,
                supplier=self.project.supplier,
                progress=_prog,
            )
        except InterruptedError:
            pass
        except Exception as exc:
            dlg.close()
            QMessageBox.critical(self, "Auto-Detect Page Range",
                                 f"Batch detection failed:\n{exc}")
            return
        finally:
            dlg.close()

        if self.project.products and not self.current_pid:
            self.current_pid = self.project.products[0].id
        self.view.refresh_annotations()
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self._set_dirty()
        note = " (stopped early)" if canceled else ""
        QMessageBox.information(
            self,
            "Auto-Detect Finished",
            f"Scanned {stats['pages_scanned']} page(s){note}:\n"
            f"• {stats['products_created']} new product(s) created\n"
            f"• {stats['annotations_created']} annotation(s) added\n"
            f"• {stats['hero_pages_paired']} hero spread page(s) paired\n"
            f"• {stats['pages_skipped']} non-product page(s) skipped",
        )

    def _on_canvas_context_menu(self, aid: str, global_pos) -> None:
        """Quick right-click actions directly on an annotation on the PDF."""
        ann = self.project.annotation(aid) if self.project else None
        if ann is None:
            return
        role = ROLE_MAP.get(ann.role)
        menu = QMenu(self)
        role_menu = menu.addMenu("Set role")
        role_actions = {}
        for r in ROLES:
            act = role_menu.addAction(r.label)
            act.setCheckable(True)
            act.setChecked(r.key == ann.role)
            role_actions[act] = r.key

        act_extract = act_feat = act_parts = None
        if role and role.kind == "table":
            menu.addSeparator()
            act_extract = menu.addAction("Extract table now")
            act_feat = menu.addAction("Import table → Product features…")
            act_parts = menu.addAction("Import table → Parts…")
        menu.addSeparator()
        act_delete = menu.addAction("Delete annotation")

        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen == act_delete:
            self._delete_annotations([aid])
        elif chosen == act_extract:
            self._extract_table_now(aid)
        elif chosen == act_feat:
            self._import_table(aid, "features")
        elif chosen == act_parts:
            self._import_table(aid, "parts")
        elif chosen in role_actions:
            self._change_role(aid, role_actions[chosen])

    def _delete_annotations(self, ids: list) -> None:
        if self.project is None or not ids:
            return
        desc_products = set()
        for aid in ids:
            ann = self.project.annotation(aid)
            if ann is not None and ann.role == "description":
                desc_products.add(ann.product_id)
            self.project.remove_annotation(aid)
        for pid in desc_products:
            product = self.project.product(pid)
            if product is not None:
                self.project.rebuild_description(product)
        self.view.refresh_annotations()
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self._set_dirty()

    def _change_role(self, aid: str, role: str) -> None:
        ann = self.project.annotation(aid) if self.project else None
        if ann is None or ann.role == role:
            return
        ann.role = role
        ann.result = {}  # stale output no longer matches the role
        self.view.refresh_annotations()
        self._reload_panel()
        self._set_dirty()

    def _on_view_annotation_selected(self, aid: str) -> None:
        ann = self.project.annotation(aid) if self.project else None
        if ann is None:
            return
        if ann.product_id != self.current_pid:
            self.current_pid = ann.product_id
            self.queue.refresh(self.project, self.current_pid)
            self._reload_panel()
        self.panel.highlight_asset(aid)

    # ---------------------------------------------------------------- product

    def _on_queue_product_selected(self, pid: str) -> None:
        if pid == self.current_pid:
            return
        self.current_pid = pid
        self._reload_panel()
        pages = self.project.pages_for_product(pid)
        if pages and self.view.page not in pages:
            self.goto_page(pages[0])

    def _reload_panel(self) -> None:
        product = self.project.product(self.current_pid) if self.project else None
        anns = (self.project.annotations_for_product(product.id)
                if product else [])
        self.panel.load_product(product, anns)

    def _on_panel_changed(self) -> None:
        self.queue.refresh(self.project, self.current_pid)
        self.view.refresh_annotations()
        self._set_dirty()

    def _set_status(self, pid: str, status: str) -> None:
        product = self.project.product(pid) if self.project else None
        if product is None:
            return
        product.status = status
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self._set_dirty()

    def _reopen_product(self, pid: str) -> None:
        product = self.project.product(pid) if self.project else None
        if product is None:
            return
        has_anns = bool(self.project.annotations_for_product(pid))
        product.status = STATUS_ANNOTATED if has_anns else STATUS_PENDING
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self._set_dirty()

    # ----------------------------------------------------------------- tables

    def _extract_table_now(self, aid: str) -> list | None:
        ann = self.project.annotation(aid) if self.project else None
        if ann is None:
            return None
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            rows, info = extract_table(
                self.project.pdf_path, ann.page, ann.rect,
                ocr_engine=self.project.settings.get("ocr_engine", "auto"),
                dpi=self.project.settings.get("crop_dpi", 300),
                mode=self.project.settings.get("extraction_mode", "ocr"))
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Extract table", f"Extraction failed:\n{exc}")
            return None
        QApplication.restoreOverrideCursor()
        if rows:
            ann.result = {**(ann.result or {}), "rows": rows}
            self._reload_panel()
            self._set_dirty()
            msg = f"Extracted table: {len(rows)} rows × {len(rows[0])} columns"
            if info.get("mode") == "ocr":
                geom = f", {info['geometry']}" if info.get("geometry") else ""
                msg += f" (pure OCR via {', '.join(info['engines'])}{geom})"
            if info.get("suspect_cells"):
                msg += (f"; {info['suspect_cells']} cell(s) in a broken font "
                        f"({', '.join(info.get('broken_fonts', []))}) re-read")
            if info.get("recovered_cells"):
                msg += (f"; {info['recovered_cells']} corrected via "
                        f"{', '.join(info['engines'])}")
            self.statusBar().showMessage(msg, 8000)
            if info.get("unreadable_cells"):
                hint = ("\n\nNo OCR engine is installed - run:\n"
                        "pip install rapidocr onnxruntime"
                        if info.get("ocr_missing") else
                        "\n\nTry a higher Crop/OCR DPI in Settings.")
                QMessageBox.warning(
                    self, "Extract table",
                    f"{info['unreadable_cells']} cell(s) use a font without a "
                    f"character map and could not be read; they were left "
                    f"blank.{hint}")
        else:
            QMessageBox.information(
                self, "Extract table",
                "No table detected in this selection.\nTry a tighter rectangle "
                "around the table, including its header row.")
        return rows

    def _import_table(self, aid: str, mode: str) -> None:
        ann = self.project.annotation(aid) if self.project else None
        if ann is None:
            return
        rows = (ann.result or {}).get("rows") or self._extract_table_now(aid)
        if not rows:
            return
        product = self.project.product(ann.product_id)
        if product is None:
            return
        dlg = TableImportDialog(rows, mode,
                                has_existing_parts=bool(product.parts),
                                parent=self)
        if not dlg.exec():
            return
        if mode == "features":
            mapping.merge_features(product.features, dlg.features)
            msg = f"Imported {len(dlg.features)} feature(s)"
        else:
            if dlg.clear_existing:
                product.parts = []
            product.parts.extend(dlg.parts)
            msg = f"Imported {len(dlg.parts)} part(s)"
        self._reload_panel()
        self.queue.refresh(self.project, self.current_pid)
        self._set_dirty()
        self.statusBar().showMessage(msg, 4000)

    # ------------------------------------------------------------- processing

    def _export_root(self) -> str:
        root = self.project.export_dir or self.project.default_export_dir()
        self.project.export_dir = root
        os.makedirs(root, exist_ok=True)
        return root

    def process_current(self) -> None:
        if self.project is None:
            return
        pid = self.current_pid
        if not pid or self.project.product(pid) is None:
            QMessageBox.information(self, "Process product",
                                    "Select a product in the Review Queue first.")
            return
        if not self.project.annotations_for_product(pid):
            QMessageBox.information(self, "Process product",
                                    "This product has no annotations yet.")
            return
        self._start_worker([pid], manifest=False)

    def export_all(self) -> None:
        if self.project is None:
            return
        pids = [p.id for p in self.project.products
                if self.project.annotations_for_product(p.id)]
        if not pids:
            QMessageBox.information(self, "Export",
                                    "No annotated products to process yet.")
            return
        self._start_worker(pids, manifest=True)

    def _start_worker(self, pids: list, manifest: bool) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        if self.project.settings.get("llm_enabled") and not self._preflight_llm():
            return
        out_root = self._export_root()
        self.worker = PipelineWorker(self.project, pids, out_root, manifest, self)
        dlg = QProgressDialog("Processing…", "Cancel", 0, len(pids), self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.canceled.connect(self.worker.requestInterruption)
        self._progress_dlg = dlg
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.done.connect(self._on_worker_done)
        self.worker.failed.connect(self._on_worker_failed)
        for w in (self.queue, self.panel):
            w.setEnabled(False)
        self.worker.start()

    def _preflight_llm(self) -> bool:
        """Warn (and let the user opt out) if the LLM stage is on but the
        Ollama server or model isn't ready, instead of silently skipping."""
        from ..processing import llm
        client = llm.OllamaClient(
            host=self.project.settings.get("llm_host", llm.DEFAULT_HOST),
            model=self.project.settings.get("llm_model", llm.DEFAULT_MODEL))
        status = client.status()
        if status == "ready":
            return True
        if status == "server-down":
            detail = (f"The LLM stage is enabled but Ollama is not reachable at "
                      f"{client.host}.")
        else:
            detail = (f"The LLM stage is enabled but model '{client.model}' is "
                      f"not pulled.\nRun:  ollama pull {client.model}")
        ret = QMessageBox.warning(
            self, "LLM not ready",
            f"{detail}\n\nProcess without the LLM stage (proofread / translate "
            f"skipped)?",
            QMessageBox.Yes | QMessageBox.Cancel)
        return ret == QMessageBox.Yes

    def llm_backend_hint(self, client) -> None:
        """After a run, note if the LLM silently fell back to CPU."""
        if getattr(client, "_force_cpu", False):
            self.statusBar().showMessage(
                "LLM ran on CPU (GPU runner unavailable on this machine).", 8000)

    def _on_worker_progress(self, i: int, total: int, message: str) -> None:
        if self._progress_dlg is not None:
            self._progress_dlg.setMaximum(total)
            self._progress_dlg.setValue(i)
            self._progress_dlg.setLabelText(message)

    def _finish_worker(self) -> None:
        if self._progress_dlg is not None:
            self._progress_dlg.close()
            self._progress_dlg = None
        self.queue.setEnabled(True)
        self.panel.setEnabled(True)
        self.queue.refresh(self.project, self.current_pid)
        self._reload_panel()
        self.view.refresh_annotations()
        self._set_dirty()

    def _on_worker_done(self, out_root: str) -> None:
        manifest = self.worker.manifest if self.worker else False
        self._finish_worker()
        note = ("\n\nimport_manifest.json was written for the Laravel importer."
                if manifest else "")
        QMessageBox.information(self, "Processing finished",
                                f"Output written to:\n{out_root}{note}")

    def _on_worker_failed(self, tb: str) -> None:
        self._finish_worker()
        QMessageBox.critical(self, "Processing failed", tb)
