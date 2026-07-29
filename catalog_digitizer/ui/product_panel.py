"""Product editor: DB-mapped fields, features, parts, and the asset list.

Field tooltips name the exact catalog column each value lands in, so the
form doubles as living documentation of the import mapping.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..schema import ROLE_MAP, ROLES


def _role_icon(color: str) -> QIcon:
    pm = QPixmap(12, 12)
    pm.fill(QColor(color))
    return QIcon(pm)


class ProductPanel(QWidget):
    changed = Signal()                 # any edit that other panels should see
    asset_goto = Signal(str)
    asset_delete = Signal(str)
    asset_extract = Signal(str)
    asset_import = Signal(str, str)    # ann_id, "features" | "parts"
    asset_role_changed = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._product = None
        self._anns: list = []
        self._loading = False
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(400)
        self._debounce.timeout.connect(self.changed.emit)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.header = QLabel("No product selected")
        self.header.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(self.header)

        form_box = QGroupBox("Product  (catalog_products)")
        form = QVBoxLayout(form_box)

        def add_field(label: str, widget, tooltip: str):
            row = QHBoxLayout()
            lab = QLabel(label)
            lab.setFixedWidth(84)
            lab.setToolTip(tooltip)
            widget.setToolTip(tooltip)
            row.addWidget(lab)
            row.addWidget(widget, 1)
            form.addLayout(row)

        self.f_title = QLineEdit()
        self.f_category = QLineEdit()
        self.f_source_url = QLineEdit()
        self.f_external_id = QLineEdit()
        self.f_description = QPlainTextEdit()
        self.f_description.setFixedHeight(84)
        add_field("Title", self.f_title, "catalog_products.title")
        add_field("Category", self.f_category,
                  "catalog_products.category_path - raw breadcrumb, e.g. "
                  "\"Modular Belts > Friction Top\". Resolved to your taxonomy "
                  "via catalog_category_type_map.")
        add_field("Source URL", self.f_source_url, "catalog_products.source_url")
        add_field("External ID", self.f_external_id,
                  "catalog_products.external_id (supplier's own product id)")
        form.addWidget(QLabel("Description  (catalog_products.description)"))
        form.addWidget(self.f_description)
        layout.addWidget(form_box)

        for w in (self.f_title, self.f_category, self.f_source_url, self.f_external_id):
            w.editingFinished.connect(self._sync_fields)
        self.f_description.textChanged.connect(self._sync_description)

        feat_box = QGroupBox("Features  (catalog_product_features - shared by all parts)")
        fv = QVBoxLayout(feat_box)
        self.features_table = QTableWidget(0, 2)
        self.features_table.setHorizontalHeaderLabels(["Name", "Value"])
        self.features_table.horizontalHeader().setStretchLastSection(True)
        self.features_table.setColumnWidth(0, 130)
        self.features_table.verticalHeader().setVisible(False)
        self.features_table.cellChanged.connect(self._sync_features)
        fv.addWidget(self.features_table)
        fb = QHBoxLayout()
        btn_add = QPushButton("+ Feature")
        btn_del = QPushButton("- Remove")
        btn_add.clicked.connect(self._add_feature_row)
        btn_del.clicked.connect(self._remove_feature_rows)
        fb.addWidget(btn_add)
        fb.addWidget(btn_del)
        fb.addStretch(1)
        fv.addLayout(fb)
        layout.addWidget(feat_box)

        parts_box = QGroupBox("Parts  (catalog_parts + part_attributes - per SKU)")
        pv = QVBoxLayout(parts_box)
        self.parts_tree = QTreeWidget()
        self.parts_tree.setHeaderLabels(["Part number", "Attributes"])
        self.parts_tree.setRootIsDecorated(False)
        self.parts_tree.setColumnWidth(0, 110)
        pv.addWidget(self.parts_tree)
        pb = QHBoxLayout()
        btn_part_del = QPushButton("- Remove part")
        btn_part_del.clicked.connect(self._remove_part_rows)
        pb.addWidget(btn_part_del)
        pb.addWidget(QLabel("Fill via a table asset: right-click → Import as Parts"))
        pb.addStretch(1)
        pv.addLayout(pb)
        layout.addWidget(parts_box)

        assets_box = QGroupBox("Assets  (annotations on the PDF)")
        av = QVBoxLayout(assets_box)
        self.assets_list = QListWidget()
        self.assets_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.assets_list.customContextMenuRequested.connect(self._asset_menu)
        self.assets_list.itemDoubleClicked.connect(
            lambda it: self.asset_goto.emit(it.data(Qt.UserRole)))
        av.addWidget(self.assets_list)
        layout.addWidget(assets_box, 1)

        self.setEnabled(False)

    # ---- loading ----

    def load_product(self, product, annotations: list) -> None:
        self._loading = True
        self._product = product
        self._anns = annotations or []
        enabled = product is not None
        self.setEnabled(enabled)
        if not enabled:
            self.header.setText("No product selected")
            self.f_title.clear()
            self.f_category.clear()
            self.f_source_url.clear()
            self.f_external_id.clear()
            self.f_description.clear()
            self.features_table.setRowCount(0)
            self.parts_tree.clear()
            self.assets_list.clear()
            self._loading = False
            return

        self.header.setText(f"{product.display_title()}   ·   {product.status}")
        self.f_title.setText(product.title)
        self.f_category.setText(product.category_path)
        self.f_source_url.setText(product.source_url)
        self.f_external_id.setText(product.external_id)
        if self.f_description.toPlainText() != product.description:
            self.f_description.setPlainText(product.description)

        self.features_table.setRowCount(0)
        for feat in product.features:
            r = self.features_table.rowCount()
            self.features_table.insertRow(r)
            self.features_table.setItem(r, 0, QTableWidgetItem(feat.get("name", "")))
            self.features_table.setItem(r, 1, QTableWidgetItem(feat.get("value", "")))

        self.parts_tree.clear()
        for part in product.parts:
            attrs = "; ".join(f"{k}={v}" for k, v in
                              (part.get("attributes") or {}).items())
            QTreeWidgetItem(self.parts_tree,
                            [part.get("part_number") or "(no SKU)", attrs])

        self.assets_list.clear()
        for ann in self._anns:
            role = ROLE_MAP.get(ann.role)
            text = f"{role.label if role else ann.role}  ·  p{ann.page + 1}"
            if ann.label:
                text += f"  ·  {ann.label}"
            item = QListWidgetItem(_role_icon(role.color if role else "#d64fd6"), text)
            item.setData(Qt.UserRole, ann.id)
            tip = [role.db_target if role else ""]
            res = ann.result or {}
            if res.get("file"):
                tip.append(f"file: {res['file']}")
            if res.get("rows"):
                tip.append(f"table: {len(res['rows'])} rows x {len(res['rows'][0])} cols")
            if res.get("engine"):
                tip.append(f"text engine: {res['engine']}")
            if res.get("warning"):
                tip.append(f"warning: {res['warning']}")
            if res.get("error"):
                tip.append(f"error: {res['error']}")
            item.setToolTip("\n".join(t for t in tip if t))
            self.assets_list.addItem(item)
        self._loading = False

    def highlight_asset(self, ann_id: str) -> None:
        for i in range(self.assets_list.count()):
            if self.assets_list.item(i).data(Qt.UserRole) == ann_id:
                self.assets_list.setCurrentRow(i)
                return

    # ---- edits -> model ----

    def _sync_fields(self) -> None:
        if self._loading or self._product is None:
            return
        p = self._product
        p.title = self.f_title.text().strip()
        p.category_path = self.f_category.text().strip()
        p.source_url = self.f_source_url.text().strip()
        p.external_id = self.f_external_id.text().strip()
        self.header.setText(f"{p.display_title()}   ·   {p.status}")
        self.changed.emit()

    def _sync_description(self) -> None:
        if self._loading or self._product is None:
            return
        self._product.description = self.f_description.toPlainText()
        self._debounce.start()

    def _sync_features(self, *_args) -> None:
        if self._loading or self._product is None:
            return
        feats = []
        for r in range(self.features_table.rowCount()):
            name_item = self.features_table.item(r, 0)
            value_item = self.features_table.item(r, 1)
            name = name_item.text().strip() if name_item else ""
            value = value_item.text().strip() if value_item else ""
            if name:
                feats.append({"name": name, "value": value})
        self._product.features = feats
        self._debounce.start()

    def _add_feature_row(self) -> None:
        if self._product is None:
            return
        r = self.features_table.rowCount()
        self._loading = True
        self.features_table.insertRow(r)
        self.features_table.setItem(r, 0, QTableWidgetItem(""))
        self.features_table.setItem(r, 1, QTableWidgetItem(""))
        self._loading = False
        self.features_table.editItem(self.features_table.item(r, 0))

    def _remove_feature_rows(self) -> None:
        rows = sorted({i.row() for i in self.features_table.selectedIndexes()},
                      reverse=True)
        self._loading = True
        for r in rows:
            self.features_table.removeRow(r)
        self._loading = False
        self._sync_features()

    def _remove_part_rows(self) -> None:
        if self._product is None:
            return
        rows = sorted({self.parts_tree.indexOfTopLevelItem(i)
                       for i in self.parts_tree.selectedItems()}, reverse=True)
        for r in rows:
            if 0 <= r < len(self._product.parts):
                del self._product.parts[r]
        self.load_product(self._product, self._anns)
        self.changed.emit()

    # ---- asset context menu ----

    def _asset_menu(self, pos) -> None:
        item = self.assets_list.itemAt(pos)
        if item is None:
            return
        aid = item.data(Qt.UserRole)
        ann = next((a for a in self._anns if a.id == aid), None)
        if ann is None:
            return
        role = ROLE_MAP.get(ann.role)

        menu = QMenu(self)
        act_goto = menu.addAction("Go to page")
        act_rename = menu.addAction("Rename…")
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

        chosen = menu.exec(self.assets_list.mapToGlobal(pos))
        if chosen is None:
            return
        if chosen == act_goto:
            self.asset_goto.emit(aid)
        elif chosen == act_rename:
            text, ok = QInputDialog.getText(self, "Rename asset",
                                            "Name (used for the exported file):",
                                            text=ann.label)
            if ok:
                ann.label = text.strip()
                self.load_product(self._product, self._anns)
                self.changed.emit()
        elif chosen == act_delete:
            self.asset_delete.emit(aid)
        elif chosen == act_extract:
            self.asset_extract.emit(aid)
        elif chosen == act_feat:
            self.asset_import.emit(aid, "features")
        elif chosen == act_parts:
            self.asset_import.emit(aid, "parts")
        elif chosen in role_actions:
            self.asset_role_changed.emit(aid, role_actions[chosen])
