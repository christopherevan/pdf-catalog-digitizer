"""PDF page viewer with pan/zoom and rectangle + freehand annotation tools.

Scene coordinates are page pixels at RENDER_SCALE; annotations convert to PDF
points by dividing by RENDER_SCALE. Zoom is a view transform on top, so
render quality is constant.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from ..schema import ROLE_MAP

RENDER_SCALE = 2.0        # scene px per PDF point; annotation geometry basis
MAX_RENDER_SCALE = 6.0    # sharpest raster kept in memory (~55 MB for A4)
MIN_DRAW_PX = 6  # scene px below which a drag is ignored as a slip


class AnnotationItem(QGraphicsPathItem):
    def __init__(self, ann, scale: float):
        super().__init__()
        self.ann_id = ann.id
        role = ROLE_MAP.get(ann.role)
        color = QColor(role.color if role else "#d64fd6")

        path = QPainterPath()
        if ann.kind == "lasso" and len(ann.polygon) >= 3:
            pts = [QPointF(x * scale, y * scale) for x, y in ann.polygon]
            path.moveTo(pts[0])
            for p in pts[1:]:
                path.lineTo(p)
            path.closeSubpath()
        else:
            x0, y0, x1, y1 = ann.rect
            path.addRect(QRectF(x0 * scale, y0 * scale,
                                (x1 - x0) * scale, (y1 - y0) * scale))
        self.setPath(path)

        pen = QPen(color, 2)
        pen.setCosmetic(True)
        self.setPen(pen)
        fill = QColor(color)
        fill.setAlpha(26)
        self.setBrush(QBrush(fill))
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setZValue(10)

        caption = role.label if role else ann.role
        if ann.label:
            caption += f" - {ann.label}"
        text = QGraphicsSimpleTextItem(caption, self)
        font = QFont()
        font.setPointSize(8)
        font.setBold(True)
        text.setFont(font)
        text.setBrush(QBrush(color))
        text.setPen(QPen(QColor(255, 255, 255, 200), 2))
        text.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        text.setPos(path.boundingRect().topLeft() + QPointF(3, 3))

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemSelectedHasChanged:
            pen = self.pen()
            pen.setWidthF(3.5 if value else 2)
            pen.setStyle(Qt.DashLine if value else Qt.SolidLine)
            self.setPen(pen)
        return super().itemChange(change, value)


class PdfView(QGraphicsView):
    annotation_drawn = Signal(str, int, list, list)  # kind, page, rect, polygon
    annotation_selected = Signal(str)
    delete_requested = Signal(list)                  # [ann_id]
    page_shown = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.doc = None
        self.page = 0
        self.tool = "pan"
        self._provider = lambda page: []
        self._zoom = 1.0
        self._drawing = False
        self._origin = None
        self._lasso_pts: list = []
        self._temp_item = None
        self._pixmap_item = None
        self._pix_scale = RENDER_SCALE
        self._refreshing = False
        # Re-render the page at the zoomed resolution shortly after the user
        # stops zooming, so deep zoom stays vector-sharp instead of blocky.
        self._rerender_timer = QTimer(self)
        self._rerender_timer.setSingleShot(True)
        self._rerender_timer.setInterval(120)
        self._rerender_timer.timeout.connect(self._maybe_rerender)

        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setBackgroundBrush(QColor("#3c3f44"))
        self._scene.selectionChanged.connect(self._on_selection_changed)

    # ---- configuration ----

    def set_annotation_provider(self, fn) -> None:
        """fn(page:int) -> list[Annotation] for that page."""
        self._provider = fn

    def set_document(self, doc) -> None:
        self.doc = doc
        self._zoom = 1.0
        self.resetTransform()
        if doc is not None:
            self.show_page(0)
            self.fit_width()
        else:
            self._scene.clear()

    def set_tool(self, tool: str) -> None:
        self.tool = tool
        if tool == "pan":
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.viewport().setCursor(Qt.OpenHandCursor)
        else:
            self.setDragMode(QGraphicsView.NoDrag)
            self.viewport().setCursor(Qt.CrossCursor)

    # ---- pages & annotations ----

    def _desired_pix_scale(self) -> float:
        return min(max(self._zoom, 1.0) * RENDER_SCALE, MAX_RENDER_SCALE)

    def show_page(self, n: int) -> None:
        if self.doc is None:
            return
        n = max(0, min(n, self.doc.page_count - 1))
        self._cancel_drawing()
        self._refreshing = True
        self._scene.clear()
        self._temp_item = None
        self.page = n
        s = self._desired_pix_scale()
        pm = QPixmap.fromImage(self.doc.render_qimage(n, s))
        self._pix_scale = s
        self._pixmap_item = self._scene.addPixmap(pm)
        self._pixmap_item.setZValue(0)
        # Scene geometry is always in RENDER_SCALE units so annotations are
        # unaffected by resolution changes; the pixmap item scales to fit.
        self._pixmap_item.setScale(RENDER_SCALE / s)
        self._scene.setSceneRect(QRectF(0, 0, pm.width() * RENDER_SCALE / s,
                                        pm.height() * RENDER_SCALE / s))
        self._refreshing = False
        self.refresh_annotations()
        self.page_shown.emit(n)

    def _maybe_rerender(self) -> None:
        if self.doc is None or self._pixmap_item is None:
            return
        desired = self._desired_pix_scale()
        if abs(desired - self._pix_scale) / self._pix_scale < 0.25:
            return
        pm = QPixmap.fromImage(self.doc.render_qimage(self.page, desired))
        self._pix_scale = desired
        self._pixmap_item.setPixmap(pm)
        self._pixmap_item.setScale(RENDER_SCALE / desired)

    def refresh_annotations(self) -> None:
        self._refreshing = True
        for it in [i for i in self._scene.items() if isinstance(i, AnnotationItem)]:
            self._scene.removeItem(it)
        for ann in self._provider(self.page):
            self._scene.addItem(AnnotationItem(ann, RENDER_SCALE))
        self._refreshing = False

    def select_annotation(self, ann_id: str) -> None:
        self._refreshing = True
        self._scene.clearSelection()
        self._refreshing = False
        for it in self._scene.items():
            if isinstance(it, AnnotationItem) and it.ann_id == ann_id:
                it.setSelected(True)
                self.centerOn(it)
                break

    def selected_annotation_ids(self) -> list:
        return [it.ann_id for it in self._scene.selectedItems()
                if isinstance(it, AnnotationItem)]

    def _on_selection_changed(self) -> None:
        if self._refreshing:
            return
        ids = self.selected_annotation_ids()
        if ids:
            self.annotation_selected.emit(ids[0])

    # ---- zoom ----

    def _apply_zoom(self, factor: float) -> None:
        new = max(0.08, min(self._zoom * factor, 12.0))
        factor = new / self._zoom
        self._zoom = new
        self.scale(factor, factor)
        self._rerender_timer.start()

    def zoom_in(self) -> None:
        self._apply_zoom(1.25)

    def zoom_out(self) -> None:
        self._apply_zoom(0.8)

    def fit_width(self) -> None:
        if self._scene.sceneRect().width() < 1:
            return
        self.resetTransform()
        z = (self.viewport().width() - 4) / self._scene.sceneRect().width()
        self._zoom = max(0.08, z)
        self.scale(self._zoom, self._zoom)
        self._rerender_timer.start()

    def fit_page(self) -> None:
        if self._scene.sceneRect().width() < 1:
            return
        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
        self._zoom = self.transform().m11()
        self._rerender_timer.start()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return super().wheelEvent(event)
        self._apply_zoom(1.25 if delta > 0 else 0.8)
        event.accept()

    # ---- drawing ----

    def _temp_pen(self) -> QPen:
        pen = QPen(QColor("#ff3355"), 2, Qt.DashLine)
        pen.setCosmetic(True)
        return pen

    def _cancel_drawing(self) -> None:
        if self._temp_item is not None and self._temp_item.scene() is self._scene:
            self._scene.removeItem(self._temp_item)
        self._temp_item = None
        self._drawing = False
        self._lasso_pts = []
        self._origin = None

    def mousePressEvent(self, event) -> None:
        if (self.tool == "pan" or event.button() != Qt.LeftButton
                or self.doc is None):
            return super().mousePressEvent(event)
        sp = self.mapToScene(event.position().toPoint())
        self._drawing = True
        if self.tool == "rect":
            self._origin = sp
            self._temp_item = self._scene.addRect(QRectF(sp, sp), self._temp_pen())
        else:
            self._lasso_pts = [sp]
            self._temp_item = self._scene.addPath(QPainterPath(sp), self._temp_pen())
        self._temp_item.setZValue(20)
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if not self._drawing:
            return super().mouseMoveEvent(event)
        sp = self.mapToScene(event.position().toPoint())
        if self.tool == "rect":
            self._temp_item.setRect(QRectF(self._origin, sp).normalized())
        else:
            last = self._lasso_pts[-1]
            if (sp - last).manhattanLength() > 2.0 / max(self._zoom, 0.01):
                self._lasso_pts.append(sp)
                path = QPainterPath(self._lasso_pts[0])
                for p in self._lasso_pts[1:]:
                    path.lineTo(p)
                self._temp_item.setPath(path)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if not self._drawing or event.button() != Qt.LeftButton:
            if self._drawing and event.button() == Qt.RightButton:
                self._cancel_drawing()
                event.accept()
                return
            return super().mouseReleaseEvent(event)
        sp = self.mapToScene(event.position().toPoint())
        page_w = self._scene.sceneRect().width()
        page_h = self._scene.sceneRect().height()

        if self.tool == "rect":
            r = QRectF(self._origin, sp).normalized()
            self._cancel_drawing()
            if r.width() >= MIN_DRAW_PX and r.height() >= MIN_DRAW_PX:
                rect = self._to_pdf_rect(r, page_w, page_h)
                self.annotation_drawn.emit("rect", self.page, rect, [])
        else:
            pts = self._lasso_pts + [sp]
            self._cancel_drawing()
            xs = [p.x() for p in pts]
            ys = [p.y() for p in pts]
            if (len(pts) >= 5 and max(xs) - min(xs) >= MIN_DRAW_PX
                    and max(ys) - min(ys) >= MIN_DRAW_PX):
                s = RENDER_SCALE
                poly = [[max(0.0, min(p.x(), page_w)) / s,
                         max(0.0, min(p.y(), page_h)) / s] for p in pts]
                rect = self._to_pdf_rect(
                    QRectF(QPointF(min(xs), min(ys)), QPointF(max(xs), max(ys))),
                    page_w, page_h)
                self.annotation_drawn.emit("lasso", self.page, rect, poly)
        event.accept()

    def _to_pdf_rect(self, r: QRectF, page_w: float, page_h: float) -> list:
        s = RENDER_SCALE
        return [
            max(0.0, min(r.left(), page_w)) / s,
            max(0.0, min(r.top(), page_h)) / s,
            max(0.0, min(r.right(), page_w)) / s,
            max(0.0, min(r.bottom(), page_h)) / s,
        ]

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            ids = self.selected_annotation_ids()
            if ids:
                self.delete_requested.emit(ids)
                event.accept()
                return
        if event.key() == Qt.Key_Escape and self._drawing:
            self._cancel_drawing()
            event.accept()
            return
        super().keyPressEvent(event)
