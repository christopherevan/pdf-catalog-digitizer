"""Page thumbnail sidebar with a background render thread."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import QListWidget, QListWidgetItem

from ..pdfcompat import fitz

THUMB_SCALE = 0.28  # of 72 dpi -> ~170 px wide for A4


class _ThumbLoader(QThread):
    thumb_ready = Signal(int, QImage)

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self) -> None:
        try:
            doc = fitz.open(self.path)  # own handle; fitz docs are not thread-safe
        except Exception:
            return
        try:
            for i in range(doc.page_count):
                if self.isInterruptionRequested():
                    break
                pix = doc[i].get_pixmap(matrix=fitz.Matrix(THUMB_SCALE, THUMB_SCALE),
                                        alpha=False)
                img = QImage(pix.samples, pix.width, pix.height, pix.stride,
                             QImage.Format_RGB888).copy()
                self.thumb_ready.emit(i, img)
        finally:
            doc.close()


class ThumbnailPanel(QListWidget):
    page_selected = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._loader = None
        self.setIconSize(QSize(170, 220))
        self.setUniformItemSizes(False)
        self.setSpacing(4)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.currentRowChanged.connect(self._on_row_changed)

    def load(self, path: str, page_count: int) -> None:
        self.stop()
        self.blockSignals(True)
        self.clear()
        for i in range(page_count):
            item = QListWidgetItem(f"Page {i + 1}")
            item.setTextAlignment(Qt.AlignHCenter)
            self.addItem(item)
        self.blockSignals(False)
        self._loader = _ThumbLoader(path, self)
        self._loader.thumb_ready.connect(self._on_thumb)
        self._loader.start()

    def stop(self) -> None:
        if self._loader is not None:
            self._loader.requestInterruption()
            self._loader.wait(3000)
            self._loader = None

    def _on_thumb(self, page: int, img: QImage) -> None:
        if page < self.count():
            self.item(page).setIcon(QIcon(QPixmap.fromImage(img)))

    def _on_row_changed(self, row: int) -> None:
        if row >= 0:
            self.page_selected.emit(row)

    def set_current_page(self, page: int) -> None:
        if self.currentRow() != page:
            self.blockSignals(True)
            self.setCurrentRow(page)
            self.blockSignals(False)
