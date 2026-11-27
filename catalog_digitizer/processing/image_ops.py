"""Raster operations: region rendering, lasso masking, trim, resize, save."""

from __future__ import annotations

import numpy as np
import cv2
from PIL import Image

from ..pdfcompat import fitz


def render_region(doc, page_no: int, rect: list, polygon: list | None = None,
                  dpi: int = 300) -> np.ndarray:
    """Render a page region to an RGB array. A lasso polygon (PDF points)
    whitens everything outside the freehand outline."""
    page = doc[page_no]
    clip = fitz.Rect(*rect) & page.rect
    if clip.is_empty or clip.width < 1 or clip.height < 1:
        raise ValueError(f"selection is outside page {page_no + 1}")
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    arr = arr[:, :, :3].copy()  # frombuffer is read-only; the mask writes into it
    if polygon and len(polygon) >= 3:
        pts = np.array(
            [[(x - clip.x0) * zoom, (y - clip.y0) * zoom] for x, y in polygon],
            dtype=np.int32,
        )
        mask = np.zeros(arr.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        arr[mask == 0] = 255
    return arr


def trim_white(arr: np.ndarray, threshold: int = 247, padding: int = 8) -> np.ndarray:
    """Crop away the white border, keeping `padding` px of margin."""
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    mask = (gray < threshold).astype(np.uint8)
    coords = cv2.findNonZero(mask)
    if coords is None:
        return arr  # blank selection; leave untouched
    x, y, w, h = cv2.boundingRect(coords)
    y0, y1 = max(0, y - padding), min(arr.shape[0], y + h + padding)
    x0, x1 = max(0, x - padding), min(arr.shape[1], x + w + padding)
    return arr[y0:y1, x0:x1]


def isolate_foreground(arr: np.ndarray, threshold: int = 247) -> np.ndarray:
    """Whiten small detached corner logos and stray edge text inside a
    rectangular `product_image` crop while preserving the main product subject.

    Gives lasso-quality clean cutouts from auto-detected rectangles (e.g.
    stripping a top-right supplier logo like 'MODUTECH' without touching the
    diagonal product render). Safe no-op on full-bleed photos or multi-item
    grids without a dominant subject.
    """
    h, w = arr.shape[:2]
    if h < 40 or w < 40:
        return arr
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    fg = (gray < threshold).astype(np.uint8) * 255
    fg_frac = float((fg > 0).mean())
    # Full-bleed or blank crop: nothing to isolate.
    if fg_frac < 0.02 or fg_frac > 0.88:
        return arr

    # Gentle close bridges light specular highlights / thin internal gaps in
    # the product without fusing a detached corner logo into the main subject.
    k = max(3, min(15, int(round(min(h, w) * 0.012)) | 1))
    closed = cv2.morphologyEx(
        fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(closed)
    if num_labels <= 2:
        return arr

    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)]
    max_area = max(areas)
    if max_area < 0.04 * h * w:
        return arr

    main_idx = 1 + areas.index(max_area)
    # Keep the primary subject, plus any substantial secondary subject (>=22%
    # of main area, e.g. a second product angle or large inset detail). Small
    # detached islands (<22% of main area — supplier logos, corner letters,
    # stray border rules or clipped table fragments) are whitened out.
    keep_mask = np.zeros((h, w), dtype=np.uint8)
    removed_any = False
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if i == main_idx or area >= 0.22 * max_area:
            keep_mask[labels == i] = 255
        else:
            removed_any = True

    if not removed_any:
        return arr

    # Slight dilation restores soft anti-aliased edge halos on kept components.
    keep_mask = cv2.dilate(
        keep_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    out = arr.copy()
    out[keep_mask == 0] = 255
    return out


def finalize(arr: np.ndarray, max_size: int = 1200, square: bool = True) -> Image.Image:
    """Cap the longest side at max_size; optionally center onto a uniform
    white max_size x max_size canvas so every exported image has identical
    dimensions."""
    img = Image.fromarray(arr)
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    if square:
        canvas = Image.new("RGB", (max_size, max_size), "white")
        canvas.paste(img, ((max_size - img.width) // 2, (max_size - img.height) // 2))
        return canvas
    return img


def save_image(img: Image.Image, path: str, fmt: str = "png", quality: int = 92) -> None:
    if fmt.lower() in ("jpeg", "jpg"):
        img.save(path, "JPEG", quality=quality, optimize=True)
    else:
        img.save(path, "PNG", optimize=True)


def process_crop(doc, page_no: int, rect: list, polygon: list | None,
                 settings: dict, role: str = "") -> Image.Image:
    """Full image pipeline for one annotation:
    render -> (lasso mask OR auto foreground isolation) -> trim -> resize."""
    arr = render_region(doc, page_no, rect, polygon, dpi=settings.get("crop_dpi", 300))
    threshold = settings.get("trim_threshold", 247)
    if (role == "product_image" and not polygon
            and settings.get("auto_isolate_product", True)):
        arr = isolate_foreground(arr, threshold=threshold)
    arr = trim_white(arr,
                     threshold=threshold,
                     padding=settings.get("trim_padding", 8))
    return finalize(arr,
                    max_size=settings.get("max_size", 1200),
                    square=settings.get("square_canvas", True))


def reference_crop(doc, page_no: int, rect: list, polygon: list | None,
                   settings: dict) -> Image.Image:
    """Faithful crop of an annotated region at full DPI - no resize, no
    canvas. Saved next to every extracted table/text so the source is always
    available for verification and OCR debugging."""
    arr = render_region(doc, page_no, rect, polygon, dpi=settings.get("crop_dpi", 300))
    arr = trim_white(arr,
                     threshold=settings.get("trim_threshold", 247),
                     padding=settings.get("trim_padding", 8))
    return Image.fromarray(arr)
