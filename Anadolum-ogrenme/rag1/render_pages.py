#!/usr/bin/env python3
"""
Render PDF pages as PNG images at 500 DPI.

Produces output_enhanced/<pdf_stem>/images/page_NNNN.png files that are
required for visual-reference cropping in the RAG pipeline.

Usage:
    python render_pages.py ../bilisim_sistemleri-3443-0-0-0-2109-V01_EISBN_yi.pdf
    python render_pages.py ../bilisim_sistemleri-....pdf --dpi 300
"""

import argparse
import time
from pathlib import Path

import fitz  # PyMuPDF

DEFAULT_DPI = 500
OUTPUT_ENHANCED = Path(__file__).parent.parent / "output_enhanced"


def render_pdf(pdf_path: Path, dpi: int = DEFAULT_DPI):
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pdf_stem = pdf_path.stem
    img_dir = OUTPUT_ENHANCED / pdf_stem / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    total = len(doc)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    print(f"Rendering {total} pages at {dpi} DPI -> {img_dir}")
    t0 = time.perf_counter()
    skipped = 0

    for i in range(total):
        img_path = img_dir / f"page_{i+1:04d}.png"
        if img_path.exists():
            skipped += 1
            continue
        page = doc[i]
        pix = page.get_pixmap(matrix=mat)
        pix.save(str(img_path))

        if (i + 1) % 20 == 0 or i == total - 1:
            elapsed = time.perf_counter() - t0
            rate = (i + 1 - skipped) / max(elapsed, 0.1)
            remaining = (total - i - 1) / max(rate, 0.01)
            print(f"  [{i+1}/{total}] {elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining")

    doc.close()
    elapsed = time.perf_counter() - t0
    print(f"Done: {total} pages rendered in {elapsed:.1f}s ({skipped} cached)")
    print(f"Output: {img_dir}")
    return img_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render PDF pages as PNG images")
    parser.add_argument("pdf", type=Path, help="Path to the PDF file")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help=f"DPI (default: {DEFAULT_DPI})")
    args = parser.parse_args()
    render_pdf(args.pdf, dpi=args.dpi)
