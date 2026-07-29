"""Thin wrapper around a PyMuPDF document for the UI thread.

Worker threads must open their own handle from `path` - a fitz Document is
not safe to share across threads.
"""

from __future__ import annotations

import os

from PySide6.QtGui import QImage

from .pdfcompat import fitz


class PdfDocument:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.doc = fitz.open(self.path)

    @property
    def page_count(self) -> int:
        return self.doc.page_count

    def page_size(self, page: int) -> tuple:
        r = self.doc[page].rect
        return r.width, r.height

    def render_qimage(self, page: int, scale: float) -> QImage:
        pix = self.doc[page].get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        img = QImage(pix.samples, pix.width, pix.height, pix.stride,
                     QImage.Format_RGB888)
        return img.copy()  # detach from the pixmap buffer before it dies

    def quick_text(self, page: int, rect: list) -> str:
        """Text-layer extraction for instant field autofill (no OCR)."""
        try:
            clip = fitz.Rect(*rect) & self.doc[page].rect
            if clip.is_empty:
                return ""
            return self.doc[page].get_text("text", clip=clip).strip()
        except Exception:
            return ""

    def close(self) -> None:
        try:
            self.doc.close()
        except Exception:
            pass
