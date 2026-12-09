"""Render the report and slide PDFs in docs/ to page images for the website.

The hosted page runs in a sandboxed frame where browsers will not open a PDF,
so the page shows the documents as images instead. Re-run after replacing
either PDF, from the repository folder:  python website/build_doc_pages.py
Needs PyMuPDF (pip install pymupdf); build_site.py itself stays standard-library only.
"""
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
PAGES = HERE / "pages"
SOURCES = {"report": ("ADHD_sex_prediction_report.pdf", 1200),   # name -> (PDF, image width in px)
           "slides": ("ADHD_sex_prediction_slides.pdf", 1600)}

PAGES.mkdir(exist_ok=True)
for old in PAGES.glob("*.jpg"):
    old.unlink()
for name, (pdf, width) in SOURCES.items():
    doc = pymupdf.open(DOCS / pdf)
    for number, page in enumerate(doc, start=1):
        zoom = width / page.rect.width
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        out = PAGES / f"{name}-{number:02d}.jpg"
        pix.save(out, jpg_quality=76)
        print(out.relative_to(HERE.parent), f"{pix.width}x{pix.height}", f"{out.stat().st_size // 1024} KB")
