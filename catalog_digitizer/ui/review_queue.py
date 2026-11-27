"""Product Review Queue - the job board for the catalog.

Every product moves pending -> annotated -> processed -> complete. The queue
shows where each one stands, filters by status, and owns the Mark Complete
sign-off.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..models import (
    STATUS_ANNOTATED,
    STATUS_COMPLETE,
    STATUS_PENDING,
    STATUS_PROCESSED,
    STATUSES,
)

STATUS_COLORS = {
    STATUS_PENDING: "#8a8f98",
    STATUS_ANNOTATED: "#1f77d0",
    STATUS_PROCESSED: "#d07a1f",
    STATUS_COMPLETE: "#159a5b",
}


class ReviewQueuePanel(QWidget):
    product_selected = Signal(str)
    new_product_requested = Signal()
    delete_product_requested = Signal(str)
    mark_complete_requested = Signal(str)
    reopen_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._refreshing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        top = QHBoxLayout()
        self.filter_combo = QComboBox()
        self.filter_combo.addItem("All statuses", "")
        self.filter_combo.addItem("⚠ Needs review", "__warnings__")
        for s in STATUSES:
            self.filter_combo.addItem(s.capitalize(), s)
        self.filter_combo.currentIndexChanged.connect(lambda _i: self._refilter())
        self.summary = QLabel("")
        top.addWidget(self.filter_combo)
        top.addStretch(1)
        top.addWidget(self.summary)
        layout.addLayout(top)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Product", "Status", "Assets", "Pages"])
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        self.tree.setColumnWidth(0, 180)
        self.tree.setColumnWidth(1, 80)
        self.tree.setColumnWidth(2, 50)
        self.tree.itemSelectionChanged.connect(self._on_selection)
        layout.addWidget(self.tree, 1)

        buttons = QHBoxLayout()
        self.btn_new = QPushButton("New Product")
        self.btn_delete = QPushButton("Delete")
        self.btn_complete = QPushButton("Mark Complete")
        self.btn_reopen = QPushButton("Reopen")
        self.btn_new.clicked.connect(self.new_product_requested.emit)
        self.btn_delete.clicked.connect(self._emit_delete)
        self.btn_complete.clicked.connect(self._emit_complete)
        self.btn_reopen.clicked.connect(self._emit_reopen)
        for b in (self.btn_new, self.btn_delete, self.btn_complete, self.btn_reopen):
            buttons.addWidget(b)
        layout.addLayout(buttons)

        self._project = None

    # ---- refresh ----

    def refresh(self, project, current_pid: str | None) -> None:
        self._project = project
        self._refreshing = True
        self.tree.clear()
        wanted = self.filter_combo.currentData() or ""
        total = complete = flagged = 0
        if project is not None:
            for p in project.products:
                total += 1
                warns = ([] if p.status == STATUS_COMPLETE
                         else project.product_warnings(p))
                if p.status == STATUS_COMPLETE:
                    complete += 1
                if warns:
                    flagged += 1
                if wanted == "__warnings__":
                    if not warns:
                        continue
                elif wanted and p.status != wanted:
                    continue
                anns = project.annotations_for_product(p.id)
                pages = ", ".join(str(pg + 1) for pg in project.pages_for_product(p.id))
                title = f"⚠ {p.display_title()}" if warns else p.display_title()
                status_txt = f"{p.status} ({len(warns)}!)" if warns else p.status
                item = QTreeWidgetItem([title, status_txt,
                                        str(len(anns)), pages])
                item.setData(0, Qt.UserRole, p.id)
                if warns:
                    tip = "Needs review:\n• " + "\n• ".join(warns)
                    for col in range(4):
                        item.setToolTip(col, tip)
                    item.setForeground(0, QBrush(QColor("#c86a00")))
                    item.setForeground(1, QBrush(QColor("#c86a00")))
                else:
                    item.setForeground(1, QBrush(QColor(STATUS_COLORS.get(p.status, "#000"))))
                self.tree.addTopLevelItem(item)
                if p.id == current_pid:
                    item.setSelected(True)
                    self.tree.setCurrentItem(item)
        if flagged:
            self.summary.setText(f"{complete}/{total} done · {flagged} flagged")
        else:
            self.summary.setText(f"{complete} / {total} complete")
        self._refreshing = False

    def _refilter(self) -> None:
        if self._project is not None:
            self.refresh(self._project, self.selected_pid())

    # ---- selection / actions ----

    def selected_pid(self) -> str | None:
        items = self.tree.selectedItems()
        return items[0].data(0, Qt.UserRole) if items else None

    def _on_selection(self) -> None:
        if self._refreshing:
            return
        pid = self.selected_pid()
        if pid:
            self.product_selected.emit(pid)

    def _emit_delete(self) -> None:
        pid = self.selected_pid()
        if pid:
            self.delete_product_requested.emit(pid)

    def _emit_complete(self) -> None:
        pid = self.selected_pid()
        if pid:
            self.mark_complete_requested.emit(pid)

    def _emit_reopen(self) -> None:
        pid = self.selected_pid()
        if pid:
            self.reopen_requested.emit(pid)
