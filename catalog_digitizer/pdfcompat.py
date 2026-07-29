"""Single import point for PyMuPDF.

Newer releases prefer `import pymupdf`, older ones only ship `fitz`.
Every module in this package imports fitz from here.
"""

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:  # pragma: no cover
    import fitz  # noqa: F401  (older PyMuPDF)
