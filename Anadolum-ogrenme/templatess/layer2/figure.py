#!/usr/bin/env python3
"""
figure.py — Detect "Şekil X.Y ..." figure blocks via PyMuPDF.

Template signature:
  - Caption label : brand red  rgb(165, 45, 59)  #A52D3B
  - Pattern       : "Şekil {chapterNo}.{figureNo}" at start of span text

Iterates ALL pages and saves result to a single JSON file.
"""

import json
import re
import fitz
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "layer2" / "figure.json"
DEFAULT_PNG    = Path(__file__).parent / "layer2" / "figure"
PNG_DPI        = 3.0

# ── colour signatures ────────────────────────────────────────────────────────
BRAND_RED      = (165, 45,  59)   # caption label colour
COLOUR_TOL     = 25

# Known template box border colours (used to build exclusion list)
BOX_BORDERS = [
    (237, 28,  36),   # dikkat red border
    (67,  151, 166),  # definition teal border
    (28,  162, 73),   # internet green border
]

# All template fill/stroke colours to exclude from figure drawings
TMPL_COLORS = BOX_BORDERS + [
    BRAND_RED,
    (34,  31,  31),   # near-black body text color
    (255, 255, 255),  # white
    (241, 225, 185),  # definition light yellow header
    (248, 196, 103),  # definition gold header
    (247, 148, 50),   # definition orange tick
    (209, 217, 221),  # light blue-gray
    (240, 90,  63),   # orange-red accent
    (129, 183, 57),   # green accent
    (37,  169, 225),  # blue accent
    (65,  199, 244),  # light blue accent
    (251, 175, 64),   # golden accent
]

SEKIL_RE = re.compile(r"^[Şş]ekil\s+\d+\.\d+")

# Ignore page header/footer zone (running titles, page numbers)
PAGE_HEADER_MARGIN = 80   # pt from top — blocks with centre y < this are page headers
PAGE_FOOTER_MARGIN = 80   # pt from bottom


def f2rgb(c):
    if c and len(c) >= 3:
        return (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
    return None


def near(rgb, ref, tol=COLOUR_TOL):
    return all(abs(rgb[i] - ref[i]) <= tol for i in range(3))


def rgb_hex(rgb):
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def color_int_to_rgb(v: int):
    return (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF


def rect_dict(r):
    return {"x1": round(r.x0, 2), "y1": round(r.y0, 2),
            "x2": round(r.x1, 2), "y2": round(r.y1, 2)}


def bbox_dict(b):
    return {"x1": round(b[0], 2), "y1": round(b[1], 2),
            "x2": round(b[2], 2), "y2": round(b[3], 2)}


def is_tmpl_color(rgb):
    return any(near(rgb, ref) for ref in TMPL_COLORS)


def find_known_box_rects(page):
    """Return fitz.Rect list of all known template box borders on the page."""
    rects = []
    for path in page.get_drawings():
        stroke = f2rgb(path.get("color"))
        rect   = path.get("rect")
        if rect and stroke and any(near(stroke, ref) for ref in BOX_BORDERS):
            rects.append(rect)
    return rects


def in_any_box(rect, box_rects, pad=5):
    """True if rect is contained (with padding) within any known template box."""
    expanded_rect = fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y1)
    for br in box_rects:
        padded = fitz.Rect(br.x0 - pad, br.y0 - pad, br.x1 + pad, br.y1 + pad)
        if padded.contains(expanded_rect):
            return True
    return False


def find_figures(page):
    """
    Detect figure blocks on the page.

    A figure block:
      1. Caption span matching SEKIL_RE with brand-red color
      2. Content above the caption (drawings + text not in template boxes)
      3. Optional "Kaynak:" line below the caption — sets the bottom boundary
    """
    # ── collect all text spans ────────────────────────────────────────────────
    all_spans = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                t = span["text"].strip()
                if not t:
                    continue
                r, g, b = color_int_to_rgb(span["color"])
                all_spans.append({
                    "text":   t,
                    "rgb":    [r, g, b],
                    "hex":    rgb_hex((r, g, b)),
                    "font":   span["font"],
                    "size":   round(span["size"], 1),
                    "flags":  span["flags"],
                    "bold":   bool(span["flags"] & (1 << 4)),
                    "italic": bool(span["flags"] & (1 << 1)),
                    "bbox":   bbox_dict(span["bbox"]),
                })

    # ── find Şekil caption spans ──────────────────────────────────────────────
    sekil_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), BRAND_RED) and SEKIL_RE.match(s["text"])
    ]

    known_box_rects = find_known_box_rects(page)
    drawings = page.get_drawings()

    figures = []
    for caption in sekil_spans:
        cap_y1 = caption["bbox"]["y1"]
        cap_y2 = caption["bbox"]["y2"]
        cap_x1 = caption["bbox"]["x1"]
        cap_x2 = caption["bbox"]["x2"]

        # ── find Kaynak line (bottom boundary) ───────────────────────────────
        kaynak_span = None
        for s in all_spans:
            if (s["bbox"]["y1"] > cap_y2 and
                    s["text"].strip().lower().startswith("kaynak") and
                    s["bbox"]["y1"] < cap_y2 + 80):
                if kaynak_span is None or s["bbox"]["y1"] < kaynak_span["bbox"]["y1"]:
                    kaynak_span = s

        bottom = (kaynak_span["bbox"]["y2"] + 5) if kaynak_span else (cap_y2 + 5)

        # ── find top boundary (content above caption) ─────────────────────────
        content_y1_candidates = [cap_y1]

        page_h = page.rect.height
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            bb = block["bbox"]
            block_rect = fitz.Rect(bb)
            block_cy   = (bb[1] + bb[3]) / 2
            if block_cy >= cap_y1:
                continue
            if block_cy < PAGE_HEADER_MARGIN or block_cy > (page_h - PAGE_FOOTER_MARGIN):
                continue
            if in_any_box(block_rect, known_box_rects):
                continue
            if bb[2] < cap_x1 - 20 or bb[0] > cap_x2 + 20:
                continue
            content_y1_candidates.append(bb[1])

        for path in drawings:
            rect   = path.get("rect")
            stroke = f2rgb(path.get("color"))
            fill   = f2rgb(path.get("fill"))
            if rect is None:
                continue
            if rect.y1 >= cap_y1:
                continue
            rect_cy = (rect.y0 + rect.y1) / 2
            if rect_cy < PAGE_HEADER_MARGIN or rect_cy > (page_h - PAGE_FOOTER_MARGIN):
                continue
            if stroke and is_tmpl_color(stroke):
                continue
            if fill and is_tmpl_color(fill):
                continue
            if in_any_box(rect, known_box_rects):
                continue
            if rect.x1 < cap_x1 - 20 or rect.x0 > cap_x2 + 20:
                continue
            content_y1_candidates.append(rect.y0)

        top_y = min(content_y1_candidates)

        # ── crop rect ────────────────────────────────────────────────────────
        x_candidates = [cap_x1, cap_x2]
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            bb = block["bbox"]
            if bb[3] < top_y or bb[1] > bottom:
                continue
            block_cy = (bb[1] + bb[3]) / 2
            if block_cy < PAGE_HEADER_MARGIN or block_cy > (page_h - PAGE_FOOTER_MARGIN):
                continue
            if in_any_box(fitz.Rect(bb), known_box_rects):
                continue
            x_candidates.extend([bb[0], bb[2]])

        for path in drawings:
            rect   = path.get("rect")
            stroke = f2rgb(path.get("color"))
            fill   = f2rgb(path.get("fill"))
            if rect is None:
                continue
            if rect.y1 < top_y or rect.y0 > bottom:
                continue
            if stroke and is_tmpl_color(stroke):
                continue
            if fill and is_tmpl_color(fill):
                continue
            if in_any_box(rect, known_box_rects):
                continue
            x_candidates.extend([rect.x0, rect.x1])

        left  = min(x_candidates) - 5
        right = max(x_candidates) + 5

        crop = {
            "x1": round(left,    2),
            "y1": round(top_y - 5, 2),
            "x2": round(right,   2),
            "y2": round(bottom,  2),
        }

        figures.append({
            "caption_span":  caption,
            "kaynak_span":   kaynak_span,
            "crop":          crop,
        })

        print(f"\n  [figure — {caption['text']}]")
        print(f"    caption bbox : {caption['bbox']}")
        print(f"    kaynak       : {kaynak_span['text'] if kaynak_span else 'NOT FOUND'}")
        print(f"    top_y        : {top_y:.2f}  → clip top = {top_y - 5:.2f}")
        print(f"    crop         : {crop}")

    return figures, all_spans


def main(pdf_path, output_path, png_base):
    doc = fitz.open(pdf_path)
    all_results = []

    for pi in range(len(doc)):
        page = doc[pi]
        pw   = round(page.rect.width,  2)
        ph   = round(page.rect.height, 2)

        figures, all_spans = find_figures(page)
        if not figures:
            continue

        print(f"\nPage {pi + 1} (idx {pi})  ({pw} x {ph} pt) — {len(figures)} figure(s)")

        for i, fig in enumerate(figures):
            entry = {
                "page_index":  pi,
                "page_number": pi + 1,
                **fig,
            }
            all_results.append(entry)

            cr = fig["crop"]
            clip = fitz.Rect(cr["x1"], cr["y1"], cr["x2"], cr["y2"])
            mat  = fitz.Matrix(PNG_DPI, PNG_DPI)
            pix  = page.get_pixmap(matrix=mat, clip=clip, colorspace=fitz.csRGB)
            png_out = Path(f"{png_base}_p{pi}_{i}.png")
            png_out.parent.mkdir(parents=True, exist_ok=True)
            pix.save(str(png_out))
            print(f"  PNG  → {png_out}  ({pix.width}x{pix.height} px)")

    output = {
        "source": {"pdf": str(pdf_path)},
        "template": {
            "name":        "figure_block",
            "description": "Şekil X.Y figure caption with content above and optional Kaynak line",
            "color_signatures": {
                "caption_brand_red": {"rgb": list(BRAND_RED), "hex": rgb_hex(BRAND_RED)},
            },
            "detection_rules": [
                "Find brand-red text span matching r'^[Şş]ekil\\s+\\d+\\.\\d+'",
                "Collect content blocks/drawings above caption, excluding known template elements",
                "Find 'Kaynak:' line below caption for bottom boundary",
                "Crop: left/right = content x-extents ±5; top = topmost content y1 - 5; bottom = kaynak y2 + 5",
            ],
        },
        "total_blocks": len(all_results),
        "figures": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nTotal figures : {len(all_results)}")
    print(f"Saved         → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect figure blocks")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--png-base", default=str(DEFAULT_PNG))
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_base))
