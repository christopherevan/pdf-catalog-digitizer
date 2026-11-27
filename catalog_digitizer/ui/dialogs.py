"""Settings dialog and the table -> features/parts import wizard."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..mapping import (
    detect_header_rows,
    flatten_headers,
    normalize,
    table_to_features,
    table_to_parts,
    transpose,
)
from ..schema import ROLE_MAP, ROLES


class SettingsDialog(QDialog):
    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Project Settings")
        self.project = project
        s = project.settings

        form = QFormLayout()
        self.f_supplier = QLineEdit(project.supplier)
        self.f_supplier.setToolTip("suppliers table - scopes every export")
        form.addRow("Supplier name", self.f_supplier)

        dir_row = QHBoxLayout()
        self.f_export_dir = QLineEdit(project.export_dir or project.default_export_dir())
        btn_browse = QPushButton("…")
        btn_browse.setFixedWidth(28)
        btn_browse.clicked.connect(self._browse)
        dir_row.addWidget(self.f_export_dir, 1)
        dir_row.addWidget(btn_browse)
        form.addRow("Export folder", dir_row)

        self.f_dpi = QSpinBox()
        self.f_dpi.setRange(72, 1200)
        self.f_dpi.setValue(s.get("crop_dpi", 300))
        self.f_dpi.setToolTip(
            "Render resolution for cropped IMAGES (product photos, drawings, "
            "reference crops).\n"
            "OCR is not limited by this: text and tables are always read at "
            "600 DPI or higher, because measurements showed 300 DPI loses the "
            "spaces inside long lines. Setting a value above 600 raises the "
            "OCR resolution too.")
        form.addRow("Image crop DPI", self.f_dpi)

        self.f_max_size = QSpinBox()
        self.f_max_size.setRange(256, 4096)
        self.f_max_size.setValue(s.get("max_size", 1200))
        form.addRow("Image max size (px)", self.f_max_size)

        self.f_square = QCheckBox("Pad to uniform square canvas")
        self.f_square.setChecked(bool(s.get("square_canvas", True)))
        form.addRow("", self.f_square)

        self.f_format = QComboBox()
        self.f_format.addItems(["png", "jpeg"])
        self.f_format.setCurrentText(s.get("image_format", "png"))
        form.addRow("Image format", self.f_format)

        self.f_quality = QSpinBox()
        self.f_quality.setRange(50, 100)
        self.f_quality.setValue(s.get("jpeg_quality", 92))
        form.addRow("JPEG quality", self.f_quality)

        self.f_threshold = QSpinBox()
        self.f_threshold.setRange(200, 255)
        self.f_threshold.setValue(s.get("trim_threshold", 247))
        self.f_threshold.setToolTip("Pixels lighter than this count as background")
        form.addRow("White-trim threshold", self.f_threshold)

        self.f_padding = QSpinBox()
        self.f_padding.setRange(0, 64)
        self.f_padding.setValue(s.get("trim_padding", 8))
        form.addRow("Trim margin (px)", self.f_padding)

        self.f_isolate = QCheckBox(
            "Auto-remove corner logos / stray text on product photos")
        self.f_isolate.setChecked(bool(s.get("auto_isolate_product", True)))
        self.f_isolate.setToolTip(
            "Automatically whitens small detached corner logos (e.g. supplier "
            "watermarks) inside rectangular Product Image crops. Manual lasso "
            "polygons and Technical Drawings are never altered.")
        form.addRow("", self.f_isolate)

        self.f_mode = QComboBox()
        self.f_mode.addItem("Pure OCR - read from pixels (most reliable)", "ocr")
        self.f_mode.addItem("Hybrid - exact text layer when healthy", "hybrid")
        self.f_mode.setCurrentIndex(
            0 if s.get("extraction_mode", "ocr") == "ocr" else 1)
        self.f_mode.setToolTip(
            "Pure OCR: tables and text are read from the rendered page - "
            "immune to broken embedded fonts and text-layer artifacts.\n"
            "Hybrid: byte-exact text layer where fonts are healthy, OCR "
            "recovery only for broken cells - best fidelity on clean PDFs.")
        form.addRow("Extraction mode", self.f_mode)

        self.f_ocr = QComboBox()
        self.f_ocr.addItems(["auto", "text-only", "paddleocr", "rapidocr", "tesseract"])
        self.f_ocr.setCurrentText(s.get("ocr_engine", "auto"))
        self.f_ocr.setToolTip("auto = PaddleOCR → RapidOCR → Tesseract, "
                              "whichever is installed. RapidOCR uses the GPU "
                              "automatically when onnxruntime-directml (or "
                              "CUDA onnxruntime-gpu) is installed.")
        form.addRow("OCR engine", self.f_ocr)

        self.f_full_pages = QCheckBox("Save whole source pages (pages/ folder)")
        self.f_full_pages.setChecked(bool(s.get("export_full_pages", True)))
        self.f_full_pages.setToolTip(
            "For each product, export every page it spans: a rendered PNG per "
            "page plus an exact vector pages.pdf, under <product>/pages/.")
        form.addRow("", self.f_full_pages)

        self.f_spacing = QCheckBox("Auto-fix glued words (Standardbelt → Standard belt)")
        self.f_spacing.setChecked(bool(s.get("auto_spacing_fix", True)))
        self.f_spacing.setToolTip(
            "Dictionary-based repair of OCR text that lost its spaces. "
            "Inserts spaces only - digits, units and codes can never change. "
            "Works with or without the LLM stage.")
        form.addRow("", self.f_spacing)

        self.f_protected = QLineEdit(", ".join(s.get("protected_words") or []))
        self.f_protected.setPlaceholderText("e.g. Flushgrid, Modubelt")
        self.f_protected.setToolTip(
            "Brand/compound terms that must never be split by the spacing fix "
            "(comma-separated). Common ones are already built in.")
        form.addRow("Protected words", self.f_protected)

        self.f_skip_pages = QLineEdit(", ".join(s.get("skip_page_patterns") or []))
        self.f_skip_pages.setPlaceholderText(
            "e.g. engineering information, technical guide")
        self.f_skip_pages.setToolTip(
            "Comma-separated title keywords for non-product reference chapters "
            "to skip during batch Auto-Detect Page Range.")
        form.addRow("Skip pages titled", self.f_skip_pages)

        self.f_skip_tables = QLineEdit(", ".join(s.get("skip_table_patterns") or []))
        self.f_skip_tables.setPlaceholderText(
            "e.g. diameter of idling rollers, backbending radius")
        self.f_skip_tables.setToolTip(
            "Comma-separated text substrings for irrelevant tables to ignore "
            "during Auto-Detect (per-supplier rule).")
        form.addRow("Skip tables matching", self.f_skip_tables)

        prof_row = QHBoxLayout()
        btn_imp_prof = QPushButton("Import Supplier Profile…")
        btn_exp_prof = QPushButton("Export Supplier Profile…")
        btn_imp_prof.clicked.connect(self._import_profile)
        btn_exp_prof.clicked.connect(self._export_profile)
        prof_row.addWidget(btn_imp_prof)
        prof_row.addWidget(btn_exp_prof)
        prof_row.addStretch(1)
        form.addRow("Supplier profile", prof_row)

        self.f_page_dpi = QSpinBox()
        self.f_page_dpi.setRange(72, 400)
        self.f_page_dpi.setValue(s.get("page_image_dpi", 150))
        self.f_page_dpi.setToolTip("Resolution of the rendered full-page PNGs "
                                   "(the pages.pdf is always exact/vector).")
        form.addRow("Full-page PNG DPI", self.f_page_dpi)

        # ---- local LLM (Ollama) proofread + translate ----
        self.f_llm_enabled = QCheckBox("Enable local LLM stage (Ollama)")
        self.f_llm_enabled.setChecked(bool(s.get("llm_enabled", False)))
        form.addRow("", self.f_llm_enabled)

        self.f_llm_model = QLineEdit(s.get("llm_model", "qwen2.5:3b"))
        self.f_llm_model.setToolTip("Ollama model tag. Default qwen2.5:3b "
                                    "fits a 2 GB GPU; use qwen2.5:7b if you "
                                    "have >= 6 GB VRAM.")
        form.addRow("LLM model", self.f_llm_model)

        self.f_llm_proofread = QComboBox()
        self.f_llm_proofread.addItem("Off", "off")
        self.f_llm_proofread.addItem("Prose only (description, title)", "prose")
        self.f_llm_proofread.addItem("All incl. feature values (guarded)", "all")
        idx = {"off": 0, "prose": 1, "all": 2}.get(s.get("llm_proofread", "prose"), 1)
        self.f_llm_proofread.setCurrentIndex(idx)
        self.f_llm_proofread.setToolTip(
            "Fix OCR spacing/segmentation. Provably non-destructive: output is "
            "accepted only if it differs from the input in whitespace alone, so "
            "digits, units and codes can never change - safe even on feature "
            "values.")
        form.addRow("Proofread / spacing", self.f_llm_proofread)

        self.f_llm_locales = QLineEdit(
            ", ".join(s.get("llm_translate_locales", []) or []))
        self.f_llm_locales.setPlaceholderText("e.g. id, ms")
        self.f_llm_locales.setToolTip(
            "Comma-separated locales to translate the DESCRIPTION into "
            "(-> catalog_translations). Features/parts are never translated. "
            "Leave empty to disable translation.")
        form.addRow("Translate description", self.f_llm_locales)

        self.llm_status = QLabel("")
        self.llm_status.setWordWrap(True)
        btn_test = QPushButton("Test Ollama connection")
        btn_test.clicked.connect(self._test_llm)
        form.addRow(btn_test, self.llm_status)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def _test_llm(self) -> None:
        from PySide6.QtWidgets import QApplication
        from ..processing import llm
        client = llm.OllamaClient(host=self.project.settings.get(
            "llm_host", llm.DEFAULT_HOST), model=self.f_llm_model.text().strip())
        status = client.status()
        if status == "server-down":
            self.llm_status.setText("❌ Ollama server not reachable at "
                                    f"{client.host}. Start Ollama and retry.")
            return
        if status == "model-missing":
            self.llm_status.setText(f"⚠ Server up, but model '{client.model}' "
                                    f"is not pulled. Run:  ollama pull {client.model}")
            return
        # Ready: probe once (loads the model) to detect a broken GPU runner.
        self.llm_status.setText("… probing model (first load can take a while)")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            result = client.probe()
        finally:
            QApplication.restoreOverrideCursor()
        if result == "ok":
            self.llm_status.setText(f"✓ Ready — {client.model} (GPU)")
        elif result == "ok-cpu":
            self.llm_status.setText(f"✓ Ready — {client.model} running on CPU "
                                    f"(GPU runner unavailable; slower but works)")
        else:
            self.llm_status.setText(f"⚠ Model present but a test call failed:\n{result}")

    def _browse(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Export folder",
                                                self.f_export_dir.text())
        if path:
            self.f_export_dir.setText(path)

    def _export_profile(self) -> None:
        default = ((self.f_supplier.text().strip().lower().replace(" ", "_") or "supplier")
                   + ".profile.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Supplier Profile", default, "Supplier profile (*.profile.json *.json)")
        if not path:
            return
        self.apply()
        self.project.export_profile(path)

    def _import_profile(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Supplier Profile", "", "Supplier profile (*.profile.json *.json)")
        if not path:
            return
        self.project.import_profile(path)
        s = self.project.settings
        self.f_supplier.setText(self.project.supplier)
        self.f_dpi.setValue(s.get("crop_dpi", 300))
        self.f_max_size.setValue(s.get("max_size", 1200))
        self.f_square.setChecked(bool(s.get("square_canvas", True)))
        self.f_format.setCurrentText(s.get("image_format", "png"))
        self.f_quality.setValue(s.get("jpeg_quality", 92))
        self.f_threshold.setValue(s.get("trim_threshold", 247))
        self.f_padding.setValue(s.get("trim_padding", 8))
        self.f_isolate.setChecked(bool(s.get("auto_isolate_product", True)))
        self.f_ocr.setCurrentText(s.get("ocr_engine", "auto"))
        self.f_mode.setCurrentIndex(
            0 if s.get("extraction_mode", "ocr") == "ocr" else 1)
        self.f_spacing.setChecked(bool(s.get("auto_spacing_fix", True)))
        self.f_protected.setText(", ".join(s.get("protected_words") or []))
        self.f_skip_pages.setText(", ".join(s.get("skip_page_patterns") or []))
        self.f_skip_tables.setText(", ".join(s.get("skip_table_patterns") or []))

    def apply(self) -> None:
        p = self.project
        p.supplier = self.f_supplier.text().strip()
        p.export_dir = self.f_export_dir.text().strip()
        p.settings.update({
            "crop_dpi": self.f_dpi.value(),
            "max_size": self.f_max_size.value(),
            "square_canvas": self.f_square.isChecked(),
            "image_format": self.f_format.currentText(),
            "jpeg_quality": self.f_quality.value(),
            "trim_threshold": self.f_threshold.value(),
            "trim_padding": self.f_padding.value(),
            "auto_isolate_product": self.f_isolate.isChecked(),
            "ocr_engine": self.f_ocr.currentText(),
            "extraction_mode": self.f_mode.currentData(),
            "export_full_pages": self.f_full_pages.isChecked(),
            "page_image_dpi": self.f_page_dpi.value(),
            "auto_spacing_fix": self.f_spacing.isChecked(),
            "protected_words": [w.strip() for w in
                                self.f_protected.text().split(",") if w.strip()],
            "skip_page_patterns": [w.strip() for w in
                                   self.f_skip_pages.text().split(",") if w.strip()],
            "skip_table_patterns": [w.strip() for w in
                                    self.f_skip_tables.text().split(",") if w.strip()],
            "llm_enabled": self.f_llm_enabled.isChecked(),
            "llm_model": self.f_llm_model.text().strip() or "qwen2.5:3b",
            "llm_proofread": self.f_llm_proofread.currentData(),
            "llm_translate_locales": [t.strip() for t in
                                      self.f_llm_locales.text().split(",")
                                      if t.strip()],
        })

    @staticmethod
    def edit(parent, project) -> bool:
        dlg = SettingsDialog(project, parent)
        if dlg.exec() == QDialog.Accepted:
            dlg.apply()
            return True
        return False


class TableImportDialog(QDialog):
    """Preview an extracted table and map it onto the schema.

    features mode -> catalog_product_features (pick name & value columns)
    parts mode    -> catalog_parts, first row = attribute group names;
                     transpose handles the common attributes-as-rows layout.
    """

    def __init__(self, rows: list, mode: str, has_existing_parts: bool = False,
                 parent=None):
        super().__init__(parent)
        self.mode = mode
        self._rows = normalize(rows)
        self.features: list = []
        self.parts: list = []
        self.clear_existing = True

        self.setWindowTitle("Import table → Product features" if mode == "features"
                            else "Import table → Parts")
        self.resize(640, 460)
        layout = QVBoxLayout(self)

        opts = QHBoxLayout()
        self.f_transpose = QCheckBox("Transpose (attributes are rows, variants are columns)")
        self.f_transpose.toggled.connect(self._on_transpose_toggled)
        opts.addWidget(self.f_transpose)
        self.f_flatten_hdr = QCheckBox("Merge multi-row header")
        self.f_flatten_hdr.setToolTip(
            "Combine grouped parent + sub-header rows (e.g. 'Strength' + "
            "'N/mm' -> 'Strength (N/mm)') before importing.")
        self.f_flatten_hdr.setChecked(
            mode == "parts" and detect_header_rows(self._rows) > 1)
        self.f_flatten_hdr.toggled.connect(self._rebuild)
        opts.addWidget(self.f_flatten_hdr)
        opts.addStretch(1)
        layout.addLayout(opts)

        opts2 = QHBoxLayout()
        if mode == "features":
            opts2.addWidget(QLabel("Name column:"))
            self.f_name_col = QComboBox()
            opts2.addWidget(self.f_name_col)
            opts2.addWidget(QLabel("Value column:"))
            self.f_value_col = QComboBox()
            opts2.addWidget(self.f_value_col)
            self.f_skip_header = QCheckBox("Skip first row")
            opts2.addWidget(self.f_skip_header)
        else:
            opts2.addWidget(QLabel("Part-number column:"))
            self.f_pn_col = QComboBox()
            opts2.addWidget(self.f_pn_col)
            self.f_clear = QCheckBox("Replace existing parts")
            self.f_clear.setChecked(True)
            self.f_clear.setVisible(has_existing_parts)
            opts2.addWidget(self.f_clear)
        opts2.addStretch(1)
        layout.addLayout(opts2)

        self.preview = QTableWidget()
        self.preview.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.preview, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._rebuild()

    def _on_transpose_toggled(self) -> None:
        base = transpose(self._rows) if self.f_transpose.isChecked() else self._rows
        self.f_flatten_hdr.blockSignals(True)
        self.f_flatten_hdr.setChecked(
            self.mode == "parts" and detect_header_rows(base) > 1)
        self.f_flatten_hdr.blockSignals(False)
        self._rebuild()

    def _current_rows(self) -> list:
        rows = transpose(self._rows) if self.f_transpose.isChecked() else self._rows
        if self.f_flatten_hdr.isChecked():
            n = detect_header_rows(rows)
            rows = flatten_headers(rows, header_rows=max(n, 2))
        return rows

    def _rebuild(self) -> None:
        rows = self._current_rows()
        ncols = max((len(r) for r in rows), default=0)
        self.preview.setRowCount(len(rows))
        self.preview.setColumnCount(ncols)
        self.preview.setHorizontalHeaderLabels(
            [f"Col {i + 1}" for i in range(ncols)])
        bold = QFont()
        bold.setBold(True)
        for ri, row in enumerate(rows):
            for ci in range(ncols):
                item = QTableWidgetItem(row[ci] if ci < len(row) else "")
                if self.mode == "parts" and ri == 0:
                    item.setFont(bold)  # header row = attribute group names
                self.preview.setItem(ri, ci, item)
        self.preview.resizeColumnsToContents()

        cols = [f"Col {i + 1}" for i in range(ncols)]
        if self.mode == "features":
            for combo, default in ((self.f_name_col, 0), (self.f_value_col, 1)):
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(cols)
                combo.setCurrentIndex(min(default, max(ncols - 1, 0)))
                combo.blockSignals(False)
        else:
            headers = rows[0] if rows else []
            self.f_pn_col.blockSignals(True)
            self.f_pn_col.clear()
            self.f_pn_col.addItem("(none - supplier publishes no SKU)", -1)
            for i, h in enumerate(headers):
                self.f_pn_col.addItem(h or f"Col {i + 1}", i)
            self.f_pn_col.blockSignals(False)

    def _accept(self) -> None:
        rows = self._current_rows()
        if self.mode == "features":
            self.features = table_to_features(
                rows,
                name_col=self.f_name_col.currentIndex(),
                value_col=self.f_value_col.currentIndex(),
                skip_first_row=self.f_skip_header.isChecked(),
            )
        else:
            pn = self.f_pn_col.currentData()
            self.parts = table_to_parts(rows, None if pn in (-1, None) else pn)
            self.clear_existing = self.f_clear.isChecked()
        self.accept()


def _role_swatch(color: str) -> QIcon:
    pm = QPixmap(12, 12)
    pm.fill(QColor(color))
    return QIcon(pm)


class AutoDetectDialog(QDialog):
    """Review auto-detected tables, images, drawings and text blocks before
    turning them into annotations on the current page."""

    selection_changed = Signal(list)  # list[DetectedRegion] currently checked

    def __init__(self, regions: list, has_current_product: bool = True,
                 default_new_product: bool | None = None,
                 parent=None):
        super().__init__(parent)
        self._regions = list(regions)
        self.selected_regions: list = []
        if default_new_product is None:
            default_new_product = not has_current_product
        self.create_new_product = bool(default_new_product)

        self.setWindowTitle("Auto-Detect Page Objects")
        self.resize(680, 420)
        layout = QVBoxLayout(self)

        hint = QLabel(
            f"Found {len(self._regions)} region(s). Uncheck anything you don't "
            "want, or adjust roles before adding. Dashed overlays on the page "
            "preview your selection live.")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        bar = QHBoxLayout()
        btn_all = QPushButton("All")
        btn_tables = QPushButton("Tables only")
        btn_visuals = QPushButton("Images & drawings")
        btn_none = QPushButton("None")
        btn_all.clicked.connect(lambda: self._check_where(lambda _r: True))
        btn_tables.clicked.connect(
            lambda: self._check_where(lambda r: ROLE_MAP[r.role].kind == "table"))
        btn_visuals.clicked.connect(
            lambda: self._check_where(lambda r: ROLE_MAP[r.role].kind == "image"))
        btn_none.clicked.connect(lambda: self._check_where(lambda _r: False))
        for b in (btn_all, btn_tables, btn_visuals, btn_none):
            bar.addWidget(b)
        bar.addStretch(1)
        layout.addLayout(bar)

        self.table = QTableWidget(len(self._regions), 4)
        self.table.setHorizontalHeaderLabels(["Add", "Role", "Preview", "Detector"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)

        self._checks: list[QCheckBox] = []
        self._combos: list[QComboBox] = []
        for i, reg in enumerate(self._regions):
            cb = QCheckBox()
            cb.setChecked(True)
            cb.toggled.connect(self._emit_preview)
            self._checks.append(cb)
            self.table.setCellWidget(i, 0, cb)

            combo = QComboBox()
            for r in ROLES:
                combo.addItem(_role_swatch(r.color), r.label, r.key)
            idx = next((k for k, r in enumerate(ROLES) if r.key == reg.role), 0)
            combo.setCurrentIndex(idx)
            combo.currentIndexChanged.connect(self._emit_preview)
            self._combos.append(combo)
            self.table.setCellWidget(i, 1, combo)

            summary = QTableWidgetItem(reg.summary or "")
            summary.setFlags(summary.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(i, 2, summary)

            src = QTableWidgetItem(reg.source or "")
            src.setFlags(src.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(i, 3, src)
        layout.addWidget(self.table, 1)

        self.f_new_product = QCheckBox(
            "Create a new product for these annotations (auto-named from Title)")
        self.f_new_product.setChecked(self.create_new_product)
        layout.addWidget(self.f_new_product)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Add Selected")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _current_selected(self) -> list:
        out = []
        for reg, cb, combo in zip(self._regions, self._checks, self._combos):
            if cb.isChecked():
                reg.role = combo.currentData()
                out.append(reg)
        return out

    def _check_where(self, predicate) -> None:
        for reg, cb, combo in zip(self._regions, self._checks, self._combos):
            reg.role = combo.currentData()
            cb.blockSignals(True)
            cb.setChecked(bool(predicate(reg)))
            cb.blockSignals(False)
        self._emit_preview()

    def _emit_preview(self) -> None:
        self.selection_changed.emit(self._current_selected())

    def _accept(self) -> None:
        self.selected_regions = self._current_selected()
        self.create_new_product = self.f_new_product.isChecked()
        self.accept()
