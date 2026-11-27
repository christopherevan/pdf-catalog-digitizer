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


_HANDLE_CURSORS = {
    "nw": Qt.SizeFDiagCursor,
    "se": Qt.SizeFDiagCursor,
    "ne": Qt.SizeBDiagCursor,
    "sw": Qt.SizeBDiagCursor,
    "n": Qt.SizeVerCursor,
    "s": Qt.SizeVerCursor,
    "w": Qt.SizeHorCursor,
    "e": Qt.SizeHorCursor,
    "move": Qt.SizeAllCursor,
}


class AnnotationItem(QGraphicsPathItem):
    def __init__(self, ann, scale: float):
        super().__init__()
        self.ann_id = ann.id
        self.ann_kind = ann.kind
        self._scale = scale
        role = ROLE_MAP.get(ann.role)
        color = QColor(role.color if role else "#d64fd6")
        self._color = color
        self._rect = QRectF()

        path = QPainterPath()
        if ann.kind == "lasso" and len(ann.polygon) >= 3:
            pts = [QPointF(x * scale, y * scale) for x, y in ann.polygon]
            path.moveTo(pts[0])
            for p in pts[1:]:
                path.lineTo(p)
            path.closeSubpath()
            self._rect = path.boundingRect()
        else:
            x0, y0, x1, y1 = ann.rect
            self._rect = QRectF(x0 * scale, y0 * scale,
                                (x1 - x0) * scale, (y1 - y0) * scale)
            path.addRect(self._rect)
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
        text.setPos(self._rect.topLeft() + QPointF(3, 3))
        self._caption = text

    def set_rect(self, r: QRectF) -> None:
        """Update rectangle geometry live during a drag or resize."""
        self._rect = QRectF(r)
        path = QPainterPath()
        path.addRect(self._rect)
        self.setPath(path)
        self._caption.setPos(self._rect.topLeft() + QPointF(3, 3))

    def _handle_points(self) -> dict[str, QPointF]:
        r = self._rect
        cx, cy = r.center().x(), r.center().y()
        return {
            "nw": r.topLeft(),
            "n": QPointF(cx, r.top()),
            "ne": r.topRight(),
            "e": QPointF(r.right(), cy),
            "se": r.bottomRight(),
            "s": QPointF(cx, r.bottom()),
            "sw": r.bottomLeft(),
            "w": QPointF(r.left(), cy),
        }

    def hit_handle(self, scene_pos: QPointF, zoom: float) -> str | None:
        """Return handle name ('nw'..'w'), 'move', or None for `scene_pos`."""
        if self.ann_kind != "rect" or not self.isSelected():
            return None
        tol = 7.0 / max(zoom, 0.15)
        for name, pt in self._handle_points().items():
            if abs(scene_pos.x() - pt.x()) <= tol and abs(scene_pos.y() - pt.y()) <= tol:
                return name
        if self._rect.contains(scene_pos):
            return "move"
        return None

    def boundingRect(self) -> QRectF:
        br = super().boundingRect()
        if self.ann_kind == "rect" and self.isSelected():
            return br.adjusted(-16, -16, 16, 16)
        return br

    def paint(self, painter: QPainter, option, widget=None) -> None:
        super().paint(painter, option, widget)
        if self.ann_kind == "rect" and self.isSelected():
            lod = option.levelOfDetailFromTransform(painter.worldTransform())
            hr = 4.2 / max(lod, 0.15)
            hpen = QPen(self._color, 1.5)
            hpen.setCosmetic(True)
            painter.setPen(hpen)
            painter.setBrush(QBrush(QColor("#ffffff")))
            for pt in self._handle_points().values():
                painter.drawRect(QRectF(pt.x() - hr, pt.y() - hr, 2 * hr, 2 * hr))

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemSelectedHasChanged:
            self.prepareGeometryChange()
            pen = self.pen()
            pen.setWidthF(3.5 if value else 2)
            pen.setStyle(Qt.DashLine if value else Qt.SolidLine)
            self.setPen(pen)
        return super().itemChange(change, value)


class PreviewItem(QGraphicsPathItem):
    """Non-interactive dashed overlay shown while reviewing auto-detected regions."""

    def __init__(self, region, scale: float):
        super().__init__()
        role = ROLE_MAP.get(region.role)
        color = QColor(role.color if role else "#d64fd6")
        x0, y0, x1, y1 = region.rect
        path = QPainterPath()
        path.addRect(QRectF(x0 * scale, y0 * scale,
                            (x1 - x0) * scale, (y1 - y0) * scale))
        self.setPath(path)

        pen = QPen(color, 2.5, Qt.DashDotLine)
        pen.setCosmetic(True)
        self.setPen(pen)
        fill = QColor(color)
        fill.setAlpha(48)
        self.setBrush(QBrush(fill))
        self.setZValue(15)

        caption = f"Auto: {role.label if role else region.role}"
        text = QGraphicsSimpleTextItem(caption, self)
        font = QFont()
        font.setPointSize(8)
        font.setBold(True)
        text.setFont(font)
        text.setBrush(QBrush(color))
        text.setPen(QPen(QColor(255, 255, 255, 220), 2))
        text.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        text.setPos(path.boundingRect().topLeft() + QPointF(3, 3))


class PdfView(QGraphicsView):
    annotation_drawn = Signal(str, int, list, list)  # kind, page, rect, polygon
    annotation_moved = Signal(str, list)             # ann_id, new [x0, y0, x1, y1]
    annotation_selected = Signal(str)
    annotation_context_menu = Signal(str, object)    # ann_id, QPoint (global)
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
        # Live drag/resize state for selected rectangle annotations in Pan mode
        self._edit_item: AnnotationItem | None = None
        self._edit_mode: str | None = None
        self._edit_orig_rect: QRectF | None = None
        self._edit_start_pos: QPointF | None = None
        self.setMouseTracking(True)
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

    def set_preview_regions(self, regions: list) -> None:
        """Show (or clear when empty) temporary auto-detect preview overlays."""
        for it in [i for i in self._scene.items() if isinstance(i, PreviewItem)]:
            self._scene.removeItem(it)
        for reg in regions or []:
            self._scene.addItem(PreviewItem(reg, RENDER_SCALE))

    def contextMenuEvent(self, event) -> None:
        if self._drawing or self.doc is None:
            return super().contextMenuEvent(event)
        sp = self.mapToScene(event.pos())
        for it in self._scene.items(sp):
            if isinstance(it, AnnotationItem):
                self._scene.clearSelection()
                it.setSelected(True)
                self.annotation_context_menu.emit(it.ann_id, event.globalPos())
                event.accept()
                return
        super().contextMenuEvent(event)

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
        self._cancel_editing()

    def _cancel_editing(self) -> None:
        if (self._edit_item is not None and self._edit_orig_rect is not None
                and self._edit_item.scene() is self._scene):
            self._edit_item.set_rect(self._edit_orig_rect)
        self._edit_item = None
        self._edit_mode = None
        self._edit_orig_rect = None
        self._edit_start_pos = None

    def _find_selected_handle(self, sp: QPointF) -> tuple[AnnotationItem | None, str | None]:
        for it in self._scene.selectedItems():
            if isinstance(it, AnnotationItem):
                mode = it.hit_handle(sp, self._zoom)
                if mode is not None:
                    return it, mode
        return None, None

    def _compute_edited_rect(self, sp: QPointF) -> QRectF:
        orig = self._edit_orig_rect
        mode = self._edit_mode
        page_w = self._scene.sceneRect().width()
        page_h = self._scene.sceneRect().height()
        x0, y0, x1, y1 = orig.left(), orig.top(), orig.right(), orig.bottom()

        if mode == "move":
            dx = sp.x() - self._edit_start_pos.x()
            dy = sp.y() - self._edit_start_pos.y()
            dx = max(-x0, min(dx, page_w - x1))
            dy = max(-y0, min(dy, page_h - y1))
            return QRectF(x0 + dx, y0 + dy, x1 - x0, y1 - y0)

        sx = max(0.0, min(sp.x(), page_w))
        sy = max(0.0, min(sp.y(), page_h))
        if "w" in mode:
            x0 = min(sx, x1 - MIN_DRAW_PX)
        if "e" in mode:
            x1 = max(sx, x0 + MIN_DRAW_PX)
        if "n" in mode:
            y0 = min(sy, y1 - MIN_DRAW_PX)
        if "s" in mode:
            y1 = max(sy, y0 + MIN_DRAW_PX)
        return QRectF(x0, y0, x1 - x0, y1 - y0)

    def mousePressEvent(self, event) -> None:
        if self.doc is None:
            return super().mousePressEvent(event)
        if self.tool == "pan":
            if event.button() == Qt.LeftButton:
                sp = self.mapToScene(event.position().toPoint())
                it, mode = self._find_selected_handle(sp)
                if it is not None and mode is not None:
                    self._edit_item = it
                    self._edit_mode = mode
                    self._edit_orig_rect = QRectF(it._rect)
                    self._edit_start_pos = sp
                    event.accept()
                    return
            return super().mousePressEvent(event)
        if event.button() != Qt.LeftButton:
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
        if self._edit_item is not None:
            sp = self.mapToScene(event.position().toPoint())
            self._edit_item.set_rect(self._compute_edited_rect(sp))
            event.accept()
            return
        if not self._drawing:
            if self.tool == "pan" and self.doc is not None:
                sp = self.mapToScene(event.position().toPoint())
                _it, mode = self._find_selected_handle(sp)
                cursor = _HANDLE_CURSORS.get(mode, Qt.OpenHandCursor)
                self.viewport().setCursor(cursor)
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
        if self._edit_item is not None:
            if event.button() == Qt.RightButton:
                self._cancel_editing()
                event.accept()
                return
            if event.button() == Qt.LeftButton:
                it = self._edit_item
                orig = self._edit_orig_rect
                final = QRectF(it._rect)
                self._edit_item = None
                self._edit_mode = None
                self._edit_orig_rect = None
                self._edit_start_pos = None
                if (abs(final.left() - orig.left()) > 0.5
                        or abs(final.top() - orig.top()) > 0.5
                        or abs(final.right() - orig.right()) > 0.5
                        or abs(final.bottom() - orig.bottom()) > 0.5):
                    page_w = self._scene.sceneRect().width()
                    page_h = self._scene.sceneRect().height()
                    rect = self._to_pdf_rect(final, page_w, page_h)
                    self.annotation_moved.emit(it.ann_id, rect)
                event.accept()
                return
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
        if event.key() == Qt.Key_Escape:
            if self._edit_item is not None:
                self._cancel_editing()
                event.accept()
                return
            if self._drawing:
                self._cancel_drawing()
                event.accept()
                return
        super().keyPressEvent(event)
