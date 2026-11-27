"""Text extraction with graceful fallbacks.

Order for engine="auto":
  1. The PDF's own text layer (exact, instant - most supplier catalogs are
     digitally produced, not scanned).
  2. PaddleOCR, if installed.
  3. RapidOCR (bundled default - light ONNX models, pip-installable).
  4. Tesseract via pytesseract, if installed.

A text layer is not trusted blindly: subsetted fonts without a ToUnicode
map make pdfminer/pdfplumber emit "(cid:123)" placeholders and can make
MuPDF emit U+FFFD or bogus code points. `looks_garbled` detects that and
routes the region to real OCR instead.

OCR engines are imported lazily so the app runs fine without them.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

from ..pdfcompat import fitz
from . import image_ops

_CID_RE = re.compile(r"\(cid:\d+\)")

# Symbols that appear *inside a word* when a font uses a shifted single-byte
# encoding without ToUnicode: with the common -25 shift, t->[  u->\  v->]
# w->^  y->`  ("Product" becomes "7YVK\J[").  These never sit between
# letters in real catalog text.
_INWORD_SYM_RE = re.compile(r"[A-Za-zÀ-ÿ][\[\\\]^`][A-Za-z0-9À-ÿ]")

# "y" is deliberately excluded: shifted encodings map the very common
# letter "r" onto "Y", which would mask the vowel starvation the rule
# relies on (")V_;YHUZMLY" = "Box Transfer" scored 3 fake vowels via Y).
_VOWELS = set("aeiouàáâãäåèéêëìíîïòóôõöùúûü")


def _line_garbled(line: str) -> bool:
    if _CID_RE.search(line) or "�" in line:
        return True
    chars = [ch for ch in line if not ch.isspace()]
    if not chars:
        return False
    # Control/private-use/unassigned chars, or CJK-and-beyond code points in
    # what should be Latin catalog text, betray an Identity-encoded font.
    weird = sum(
        1 for ch in chars
        if unicodedata.category(ch) in ("Cc", "Co", "Cn") or ord(ch) >= 0x2E80
    )
    if weird / len(chars) > 0.2:
        return True
    if _INWORD_SYM_RE.search(line):
        return True
    # Shifted encodings turn English into vowel-free noise ("LULÄ[Z"): real
    # vowels land on consonants, so almost no output letter is a vowel.
    # Only judge lines that are mostly letters - unit strings like
    # "kg/m² | lb/sqft²" are legitimately vowel-poor but symbol-heavy.
    letters = [ch for ch in line if ch.isalpha()]
    if letters:
        vowel_ratio = sum(1 for ch in letters if ch.lower() in _VOWELS) / len(letters)
        if (len(letters) >= 10 and len(letters) / len(chars) > 0.6
                and vowel_ratio < 0.15):
            return True
        # Short shifted fragments (")V_;YHUZMLY" for "Box Transfer"): two or
        # more distinct suspicious symbols plus vowel starvation.
        syms = {ch for ch in line if ch in "[\\]^_`{|};"}
        if len(syms) >= 2 and len(letters) >= 5 and vowel_ratio < 0.2:
            return True
    return False


def looks_garbled(text: str) -> bool:
    """True when extracted text is glyph-id noise rather than real content.
    Judged per line so one broken heading font flags a mixed block."""
    if not text or not text.strip():
        return False
    return any(_line_garbled(line) for line in text.splitlines() if line.strip())


# ---- engines (lazy singletons) ----

_paddle = None
_paddle_failed = False
_rapid = None
_rapid_failed = False


def _get_paddle():
    global _paddle, _paddle_failed
    if _paddle is None and not _paddle_failed:
        try:
            from paddleocr import PaddleOCR
            _paddle = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        except Exception:
            _paddle_failed = True
    return _paddle


def _paddle_text(arr: np.ndarray) -> str | None:
    engine = _get_paddle()
    if engine is None:
        return None
    try:
        bgr = arr[:, :, ::-1].copy()
        result = engine.ocr(bgr)
        lines = []
        for page_result in result or []:
            for line in page_result or []:
                # line = [box, (text, confidence)] across paddleocr 2.x
                try:
                    lines.append(str(line[1][0]))
                except Exception:
                    continue
        return "\n".join(lines).strip()
    except Exception:
        return None


_rapid_backend = "unavailable"


def _get_rapid():
    """RapidOCR, supporting both the modern `rapidocr` package (Python 3.10-
    3.14+) and legacy `rapidocr-onnxruntime`. Prefers GPU execution providers
    when the installed onnxruntime exposes them (DirectML on Windows, or
    CUDA) and falls back to CPU transparently."""
    global _rapid, _rapid_failed, _rapid_backend
    if _rapid is None and not _rapid_failed:
        RapidOCR = None
        api = None
        try:
            from rapidocr import RapidOCR as _RapidV2
            RapidOCR, api = _RapidV2, "v2"
        except Exception:
            try:
                from rapidocr_onnxruntime import RapidOCR as _RapidV1
                RapidOCR, api = _RapidV1, "v1"
            except Exception:
                _rapid_failed = True
                return None

        providers = []
        try:
            import onnxruntime
            providers = onnxruntime.get_available_providers()
        except Exception:
            pass

        attempts = []
        if api == "v2":
            if "DmlExecutionProvider" in providers:
                attempts.append(
                    ({"params": {"EngineConfig.onnxruntime.use_dml": True}},
                     "gpu-directml"))
            if "CUDAExecutionProvider" in providers:
                attempts.append(
                    ({"params": {"EngineConfig.onnxruntime.use_cuda": True}},
                     "gpu-cuda"))
            attempts.append(({}, "cpu"))
        else:
            if "DmlExecutionProvider" in providers:
                attempts.append(({"det_use_dml": True, "cls_use_dml": True,
                                  "rec_use_dml": True}, "gpu-directml"))
            if "CUDAExecutionProvider" in providers:
                attempts.append(({"det_use_cuda": True, "cls_use_cuda": True,
                                  "rec_use_cuda": True}, "gpu-cuda"))
            attempts.append(({}, "cpu"))

        for kwargs, backend in attempts:
            try:
                _rapid = RapidOCR(**kwargs)
                _rapid_backend = backend
                break
            except Exception:
                continue
        if _rapid is None:
            _rapid_failed = True
    return _rapid


def _parse_rapid_boxes(output) -> list:
    """Normalize output from both `rapidocr` v2/v3 (`RapidOCROutput`) and
    legacy `rapidocr-onnxruntime` v1 (`(result, elapse)` tuple) into
    `[(x0, y0, x1, y1, text), ...]`."""
    if output is None:
        return []
    # v2/v3 RapidOCROutput object (.boxes + .txts)
    if hasattr(output, "txts"):
        raw_boxes = getattr(output, "boxes", None)
        if raw_boxes is None:
            raw_boxes = getattr(output, "dt_boxes", None)
        raw_txts = getattr(output, "txts", None) or ()
        if raw_boxes is None:
            return []
        boxes = []
        for quad, text in zip(raw_boxes, raw_txts):
            try:
                xs = [float(p[0]) for p in quad]
                ys = [float(p[1]) for p in quad]
                boxes.append((min(xs), min(ys), max(xs), max(ys), str(text)))
            except Exception:
                continue
        return boxes

    # v1 tuple: (result_list, elapse_list)
    result = output[0] if isinstance(output, tuple) and len(output) == 2 else output
    boxes = []
    for item in result or []:
        try:
            quad, text = item[0], str(item[1])
            xs = [float(p[0]) for p in quad]
            ys = [float(p[1]) for p in quad]
            boxes.append((min(xs), min(ys), max(xs), max(ys), text))
        except Exception:
            continue
    return boxes


def _parse_rapid_rec(output) -> str:
    """Normalize single-line recognition output (`use_det=False, use_rec=True`)
    across `rapidocr` v2/v3 (`TextRecOutput`) and legacy v1."""
    if output is None:
        return ""
    if hasattr(output, "txts"):
        txts = getattr(output, "txts", None) or ()
        return " ".join(str(t).strip() for t in txts if str(t).strip()).strip()
    if hasattr(output, "txt"):
        return str(getattr(output, "txt") or "").strip()
    res = output[0] if isinstance(output, tuple) and len(output) == 2 else output
    if res and len(res) > 0:
        first = res[0]
        if isinstance(first, (list, tuple)) and first:
            return str(first[0]).strip()
        return str(first).strip()
    return ""


def backend_info() -> str:
    """Human-readable OCR backend description for logs/status bar."""
    _get_rapid()
    return f"rapidocr[{_rapid_backend}]"


def _line_group(boxes: list) -> list:
    """Group (x0, y0, x1, y1, text) boxes into visual lines, top-to-bottom.

    The detector regularly splits one printed line into several boxes (a wide
    heading becomes "Product Features and Functional" + "Benefits"), and it
    does not return them in reading order. Grouping by vertical overlap
    restores the printed line structure.
    """
    out = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        h = b[3] - b[1]
        if out:
            p = out[-1]
            overlap = min(p[3], b[3]) - max(p[1], b[1])
            if overlap > 0.4 * min(h, p[3] - p[1]):
                p[0], p[1] = min(p[0], b[0]), min(p[1], b[1])
                p[2], p[3] = max(p[2], b[2]), max(p[3], b[3])
                p[4].append(b)
                continue
        out.append([b[0], b[1], b[2], b[3], [b]])
    for line in out:
        line[4].sort(key=lambda b: b[0])      # left-to-right within the line
    return out


def _assemble_lines(bgr: np.ndarray, boxes: list, engine) -> str:
    """Rebuild the text line by line, re-reading each whole line's pixels.

    Re-recognising the merged line fixes several detector artefacts at once:
    a line split across boxes (with a garbled character at the seam), a
    leading bullet/hyphen cropped just outside the box, and words glued
    together at a box edge.
    """
    height, width = bgr.shape[:2]
    lines = []
    for x0, y0, x1, y1, members in _line_group(boxes):
        text = " ".join(b[4] for b in members).strip()
        pad_x, pad_y = 0.012 * width, 0.25 * (y1 - y0)
        crop = bgr[int(max(0, y0 - pad_y)):int(min(height, y1 + pad_y)),
                   int(max(0, x0 - pad_x)):int(min(width, x1 + pad_x))]
        if crop.size:
            try:
                out = engine(crop, use_det=False, use_cls=False, use_rec=True)
                rec = _parse_rapid_rec(out)
                if rec:
                    text = rec
            except Exception:
                pass                          # keep the joined box texts
        if text:
            lines.append(text)
    return "\n".join(lines)


def _rapid_text(arr: np.ndarray) -> str | None:
    engine = _get_rapid()
    if engine is None:
        return None
    try:
        bgr = arr[:, :, ::-1].copy()
        # Pass use_det/use_cls/use_rec explicitly: rapidocr v2/v3 persists
        # per-call flag overrides on the engine instance across calls.
        boxes = _parse_rapid_boxes(
            engine(bgr, use_det=True, use_cls=True, use_rec=True))
        if not boxes:
            return ""
        return _assemble_lines(bgr, boxes, engine)
    except Exception:
        return None


def _tesseract_text(arr: np.ndarray) -> str | None:
    try:
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.fromarray(arr)).strip()
    except Exception:
        return None


_ENGINE_FUNCS = {
    "paddleocr": _paddle_text,
    "rapidocr": _rapid_text,
    "tesseract": _tesseract_text,
}
_AUTO_ORDER = ["paddleocr", "rapidocr", "tesseract"]


def _rapid_boxes(arr: np.ndarray) -> list | None:
    engine = _get_rapid()
    if engine is None:
        return None
    try:
        return _parse_rapid_boxes(
            engine(arr[:, :, ::-1].copy(),
                   use_det=True, use_cls=True, use_rec=True))
    except Exception:
        return None


def _paddle_boxes(arr: np.ndarray) -> list | None:
    engine = _get_paddle()
    if engine is None:
        return None
    try:
        result = engine.ocr(arr[:, :, ::-1].copy())
    except Exception:
        return None
    boxes = []
    for page_result in result or []:
        for line in page_result or []:
            try:
                quad, text = line[0], str(line[1][0])
                xs = [p[0] for p in quad]
                ys = [p[1] for p in quad]
                boxes.append((min(xs), min(ys), max(xs), max(ys), text))
            except Exception:
                continue
    return boxes


def _tesseract_boxes(arr: np.ndarray) -> list | None:
    try:
        import pytesseract
        from PIL import Image
        data = pytesseract.image_to_data(Image.fromarray(arr),
                                         output_type=pytesseract.Output.DICT)
    except Exception:
        return None
    lines: dict = {}
    for i, word in enumerate(data.get("text", [])):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        x0, y0 = data["left"][i], data["top"][i]
        x1, y1 = x0 + data["width"][i], y0 + data["height"][i]
        if key in lines:
            bx0, by0, bx1, by1, words = lines[key]
            lines[key] = (min(bx0, x0), min(by0, y0),
                          max(bx1, x1), max(by1, y1), words + [word])
        else:
            lines[key] = (x0, y0, x1, y1, [word])
    return [(x0, y0, x1, y1, " ".join(words))
            for x0, y0, x1, y1, words in lines.values()]


_BOX_FUNCS = {
    "paddleocr": _paddle_boxes,
    "rapidocr": _rapid_boxes,
    "tesseract": _tesseract_boxes,
}

_OCR_MARGIN = 16  # white px around OCR inputs; edge-touching text detects poorly

# Unambiguous CJK / fullwidth OCR lookalikes emitted by multilingual models
# (such as RapidOCR's bundled PP-OCRv6_rec_small) on degraded Latin symbols.
_DEG_LOOKALIKE_RE = re.compile(r"(?:[。｡º˚]|(?<=°)[。｡])\s*([CF])\b")
_DEG_TRAILING_STOP_RE = re.compile(r"°[。｡]+")
_FULLWIDTH_MAP = str.maketrans({
    "℃": "°C",
    "℉": "°F",
    "｜": "|",
    "／": "/",
    "－": "-",
})


def normalize_ocr_symbols(text: str) -> str:
    """Canonicalize unambiguous CJK/fullwidth OCR lookalikes without altering
    numeric data or legitimate Latin text."""
    if not text:
        return text
    out = text.translate(_FULLWIDTH_MAP)
    out = _DEG_LOOKALIKE_RE.sub(r"°\1", out)
    out = _DEG_TRAILING_STOP_RE.sub("°", out)
    return out


def _luminance(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr.astype(np.float32)
    return (0.299 * arr[:, :, 0].astype(np.float32)
            + 0.587 * arr[:, :, 1].astype(np.float32)
            + 0.114 * arr[:, :, 2].astype(np.float32))


def _interior_patch(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    my = min(max(1, h // 10), 4) if h >= 12 else 0
    mx = min(max(1, w // 10), 4) if w >= 12 else 0
    return gray[my:h - my, mx:w - mx] if (my or mx) else gray


def has_visible_glyphs(arr: np.ndarray) -> bool:
    """True when an interior cell/panel crop has real glyph contrast rather
    than a solid/uniform background fill."""
    if arr is None or arr.size == 0:
        return False
    inner = _interior_patch(_luminance(arr))
    if inner.size < 9:
        return False
    p2, p98 = np.percentile(inner, (2, 98))
    return float(p98 - p2) >= 28.0 and float(inner.std()) >= 8.0


def is_light_on_dark(arr: np.ndarray) -> bool:
    """True when text strokes are brighter than the cell/panel background
    (covers both white-on-red/navy AND white-on-medium-grey table cells)."""
    if arr is None or arr.size == 0:
        return False
    inner = _interior_patch(_luminance(arr))
    if inner.size < 9:
        return False
    p2, med, p98 = np.percentile(inner, (2, 50, 98))
    bright_tail = float(p98 - med)
    dark_tail = float(med - p2)
    if med < 205.0 and bright_tail >= 35.0 and bright_tail > 1.5 * dark_tail:
        return True
    if med < 110.0 and bright_tail >= 20.0 and bright_tail >= dark_tail:
        return True
    return False


def _prep_for_ocr(arr: np.ndarray) -> np.ndarray:
    """Light-touch preprocessing for a born-digital render.

    No binarization - the detection/recognition models want smooth
    anti-aliasing gradients. Two things that measurably help:
      1. Invert light-on-dark/grey crops (white text on red, navy, or medium
         grey cells) and stretch the inverted background up to crisp white so
         strokes become dark-on-white without losing anti-aliasing.
      2. Add a white margin so glyphs never touch the image edge.
    """
    if is_light_on_dark(arr) or float(arr.mean()) < 110.0:
        gray = _luminance(arr)
        inv = 255.0 - gray
        bg = float(np.median(_interior_patch(inv)))
        scale = 255.0 / max(bg, 30.0)
        stretched = np.clip(inv * scale, 0.0, 255.0).astype(np.uint8)
        arr = np.stack([stretched, stretched, stretched], axis=-1)
    m = _OCR_MARGIN
    return np.pad(arr, ((m, m), (m, m), (0, 0)), mode="constant",
                  constant_values=255)


def raster_ocr_boxes(doc, page_no: int, rect: list, polygon: list | None = None,
                     engine: str = "auto", dpi: int = 300) -> dict | None:
    """OCR a region and return line boxes in PDF points:
    {"boxes": [(x0, y0, x1, y1, text)], "engine": str}, or None when no
    box-capable OCR engine is installed."""
    page_rect = doc[page_no].rect
    clip = fitz.Rect(*rect) & page_rect
    if clip.is_empty:
        return {"boxes": [], "engine": "none"}
    try:
        arr = image_ops.render_region(doc, page_no, rect, polygon, dpi=dpi)
    except ValueError:
        return {"boxes": [], "engine": "none"}
    arr = _prep_for_ocr(arr)
    zoom = dpi / 72.0
    m = _OCR_MARGIN  # subtract the padding before mapping back to PDF points
    order = _AUTO_ORDER if engine == "auto" else [engine]
    for name in order:
        func = _BOX_FUNCS.get(name)
        if func is None:
            continue
        boxes = func(arr)
        if boxes is not None:
            return {"boxes": [(clip.x0 + (x0 - m) / zoom,
                               clip.y0 + (y0 - m) / zoom,
                               clip.x0 + (x1 - m) / zoom,
                               clip.y0 + (y1 - m) / zoom, text)
                              for x0, y0, x1, y1, text in boxes],
                    "engine": name}
    return None


def raster_ocr(doc, page_no: int, rect: list, polygon: list | None = None,
               engine: str = "auto", dpi: int = 300) -> dict | None:
    """OCR a rendered page region. Returns {"text", "engine"} from the first
    available engine, or None when no OCR engine is installed (auto mode)."""
    try:
        arr = image_ops.render_region(doc, page_no, rect, polygon, dpi=dpi)
    except ValueError:
        return {"text": "", "engine": "none"}
    arr = _prep_for_ocr(arr)
    order = _AUTO_ORDER if engine == "auto" else [engine]
    for name in order:
        func = _ENGINE_FUNCS.get(name)
        if func is None:
            continue
        text = func(arr)
        if text is not None:
            return {"text": text, "engine": name}
    return None if engine == "auto" else {"text": "", "engine": f"{engine}-unavailable"}


def _collect_lines(page, clip) -> list:
    """Text-layer lines with their bboxes, in reading order."""
    lines = []
    for block in page.get_text("dict", clip=clip).get("blocks", []):
        for line in block.get("lines", []):
            text = "".join(s.get("text", "") for s in line.get("spans", []))
            if text.strip():
                lines.append((text.strip(), line.get("bbox")))
    return lines


def extract_text(doc, page_no: int, rect: list, polygon: list | None = None,
                 engine: str = "auto", dpi: int = 300) -> dict:
    """Returns {"text": str, "engine": str}.

    Mixed blocks are handled line by line: a heading in a broken shifted
    font gets OCR'd from its own raster while the healthy bullet lines
    around it keep their exact text-layer content."""
    if engine in ("auto", "text-only"):
        page = doc[page_no]
        clip = fitz.Rect(*rect) & page.rect
        lines = [] if clip.is_empty else _collect_lines(page, clip)
        joined = "\n".join(t for t, _ in lines)
        bad = {i for i, (t, _) in enumerate(lines) if looks_garbled(t)}
        if joined and not bad:
            return {"text": joined, "engine": "pdf-text"}
        if engine == "text-only":
            return {"text": joined, "engine": "pdf-text"}

        if lines and bad and len(bad) < len(lines):
            fixed, engines_used, unrecovered = [], set(), 0
            for i, (text, bbox) in enumerate(lines):
                if i not in bad:
                    fixed.append(text)
                    continue
                line_rect = [bbox[0] - 1.5, bbox[1] - 1.5,
                             bbox[2] + 1.5, bbox[3] + 1.5]
                # Single lines are tiny; render them at 600 DPI so even 6 pt
                # type reaches the recognizer's preferred glyph height.
                res = raster_ocr(doc, page_no, line_rect, engine="auto",
                                 dpi=max(dpi, 600))
                if res and res["text"] and not looks_garbled(res["text"]):
                    fixed.append(" ".join(res["text"].split()))
                    engines_used.add(res["engine"])
                else:
                    unrecovered += 1  # drop the noise line entirely
            if engines_used or unrecovered:
                name = "pdf-text+" + "+".join(sorted(engines_used)) \
                    if engines_used else "pdf-text-partial"
                return {"text": "\n".join(fixed), "engine": name}

        # Empty or fully-garbled region: OCR the whole selection.
        result = raster_ocr(doc, page_no, rect, polygon, engine="auto", dpi=dpi)
        if result is None and lines:
            good = "\n".join(t for i, (t, _) in enumerate(lines) if i not in bad)
            return {"text": good, "engine": "pdf-text-partial"}
    else:
        result = raster_ocr(doc, page_no, rect, polygon, engine=engine, dpi=dpi)
    if result is None:
        return {"text": "", "engine": "no-ocr-engine-installed"}
    return result
