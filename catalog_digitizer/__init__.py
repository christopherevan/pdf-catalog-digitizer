"""Catalog Digitizer - interactive ETL for supplier PDF catalogs.

Stage 1 of the product import pipeline: annotate a supplier PDF, extract
images / drawings / tables / text per product, and export a structured
folder + JSON manifest shaped for the Laravel catalog schema
(2026_07_19_000515_create_catalog_tables.php).
"""

__version__ = "0.1.0"
