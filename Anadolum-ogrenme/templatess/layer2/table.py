#!/usr/bin/env python3
"""
table.py — Detect "Tablo X.Y ..." table blocks via PyMuPDF.

Detection strategy (colour-independent for the table body):
  1. Find brand-red  rgb(165,45,59)  span matching "Tablo {N}.{N}" — caption may be above or below the table.
  2. Find the nearest "Kaynak:" line near the caption  → bottom boundary.
     Fallback (no Kaynak): cluster drawings immediately below caption by gap,
     use the last drawing in the continuous cluster as the bottom.
  3. Collect x-extents from all text blocks and drawings in the y-range,
     excluding page header/footer zones and known template boxes (dikkat / definition / internet).
  4. Crop: x_min-5, caption_y1-5, x_max+5, bottom+5.

Iterates ALL pages and saves result to a single JSON file.
"""

import json
import re
import fitz
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "layer2" / "table.json"
DEFAULT_PNG    = Path(__file__).parent / "layer2" / "table"
PNG_DPI        = 3.0

# ── colour signatures ────────────────────────────────────────────────────────
BRAND_RED  = (165, 45, 59)   # caption label colour — the ONLY colour rule
COLOUR_TOL = 25

# Known template box border colours (to exclude their contents from x-scan)
BOX_BORDERS = [
    (237, 28,  36),   # dikkat red border
    (67,  151, 166),  # definition teal border
    (28,  162, 73),   # internet green border
]

TABLO_RE = re.compile(r"^Tablo\s+\d+\.\d+")

# Page header / footer exclusion zones
PAGE_HEADER_MARGIN = 80   # pt from top
PAGE_FOOTER_MARGIN = 80   # pt from bottom

# Fallback: maximum vertical gap (pt) allowed inside a drawing cluster
MAX_CLUSTER_GAP = 30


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


def bbox_dict(b):
    return {"x1": round(b[0], 2), "y1": round(b[1], 2),
            "x2": round(b[2], 2), "y2": round(b[3], 2)}


def find_known_box_rects(page):
    rects = []
    for path in page.get_drawings():
        stroke = f2rgb(path.get("color"))
        rect   = path.get("rect")
        if rect and stroke and any(near(stroke, ref) for ref in BOX_BORDERS):
            rects.append(rect)
    return rects


def in_any_box(r, box_rects, pad=5):
    fr = fitz.Rect(r[0], r[1], r[2], r[3]) if not isinstance(r, fitz.Rect) else r
    for br in box_rects:
        if fitz.Rect(br.x0-pad, br.y0-pad, br.x1+pad, br.y1+pad).contains(fr):
            return True
    return False


def find_tables(page):
    """
    Detect table blocks using brand-red caption as sole colour anchor.
    Caption may appear above or below the table.
    All crop boundaries are derived from spatial coordinates only.
    """
    page_h = page.rect.height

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

    # ── find Tablo caption spans ──────────────────────────────────────────────
    tablo_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), BRAND_RED) and TABLO_RE.match(s["text"])
    ]

    known_box_rects = find_known_box_rects(page)
    drawings        = page.get_drawings()

    tables = []
    for caption in tablo_spans:
        cap_y1 = caption["bbox"]["y1"]
        cap_y2 = caption["bbox"]["y2"]

        # ── bottom boundary: Kaynak line ──────────────────────────────────────
        kaynak_span = None
        for s in all_spans:
            sy1 = s["bbox"]["y1"]
            if sy1 > cap_y2 and s["text"].strip().lower().startswith("kaynak"):
                if sy1 < cap_y2 + 500:
                    if kaynak_span is None or sy1 < kaynak_span["bbox"]["y1"]:
                        kaynak_span = s

        if kaynak_span:
            bottom = kaynak_span["bbox"]["y2"]
            bottom_src = "kaynak"
        else:
            draw_y2s = sorted(
                r.y1
                for path in drawings
                for r in [path.get("rect")]
                if r is not None and r.y0 >= cap_y2 - 2
                and not in_any_box(r, known_box_rects)
                and (r.y0 + r.y1) / 2 < page_h - PAGE_FOOTER_MARGIN
            )
            cluster_bottom = cap_y2
            for y in draw_y2s:
                if y - cluster_bottom > MAX_CLUSTER_GAP:
                    break
                cluster_bottom = max(cluster_bottom, y)
            bottom = cluster_bottom
            bottom_src = "drawing-cluster"

        # ── collect x-extents from everything between caption and bottom ──────
        x_vals = [caption["bbox"]["x1"], caption["bbox"]["x2"]]

        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            bb   = block["bbox"]
            bcy  = (bb[1] + bb[3]) / 2
            if bcy < PAGE_HEADER_MARGIN or bcy > page_h - PAGE_FOOTER_MARGIN:
                continue
            if bb[3] < cap_y1 or bb[1] > bottom:
                continue
            if in_any_box(fitz.Rect(bb), known_box_rects):
                continue
            x_vals.extend([bb[0], bb[2]])

        for path in drawings:
            rect = path.get("rect")
            if rect is None:
                continue
            rcy = (rect.y0 + rect.y1) / 2
            if rcy < PAGE_HEADER_MARGIN or rcy > page_h - PAGE_FOOTER_MARGIN:
                continue
            if rect.y1 < cap_y1 or rect.y0 > bottom:
                continue
            if in_any_box(rect, known_box_rects):
                continue
            x_vals.extend([rect.x0, rect.x1])

        left  = min(x_vals) - 5
        right = max(x_vals) + 5

        crop = {
            "x1": round(left,    2),
            "y1": round(cap_y1 - 5, 2),
            "x2": round(right,   2),
            "y2": round(bottom + 5, 2),
        }

        # ── collect content spans inside the crop area ────────────────────────
        content_spans = []
        for s in all_spans:
            cx = (s["bbox"]["x1"] + s["bbox"]["x2"]) / 2
            cy = (s["bbox"]["y1"] + s["bbox"]["y2"]) / 2
            if crop["x1"] <= cx <= crop["x2"] and cap_y1 <= cy <= bottom:
                content_spans.append(s)

        full_text = " ".join(s["text"].replace("\xad", "") for s in content_spans)

        tables.append({
            "caption_span":  caption,
            "kaynak_span":   kaynak_span,
            "crop":          crop,
            "bottom_source": bottom_src,
            "content_spans": content_spans,
            "full_text":     full_text,
        })

        print(f"\n  [table — {caption['text']}]")
        print(f"    caption bbox  : {caption['bbox']}")
        print(f"    bottom source : {bottom_src}"
              f"  ({kaynak_span['text'] if kaynak_span else f'y={bottom:.1f}'})")
        print(f"    crop          : {crop}")

    return tables, all_spans


def main(pdf_path, output_path, png_base):
    doc = fitz.open(pdf_path)
    all_results = []

    for pi in range(len(doc)):
        page = doc[pi]
        pw   = round(page.rect.width,  2)
        ph   = round(page.rect.height, 2)

        tables, _ = find_tables(page)
        if not tables:
            continue

        print(f"\nPage {pi + 1} (idx {pi})  ({pw} x {ph} pt) — {len(tables)} table(s)")

        for i, tbl in enumerate(tables):
            entry = {
                "page_index":  pi,
                "page_number": pi + 1,
                **tbl,
            }
            all_results.append(entry)

            cr   = tbl["crop"]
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
            "name":        "table_block",
            "description": "Tablo X.Y caption (above or below) with content detected by coordinates only",
            "color_signatures": {
                "caption_brand_red": {"rgb": list(BRAND_RED), "hex": rgb_hex(BRAND_RED)},
            },
            "detection_rules": [
                "Find brand-red span matching r'^Tablo\\s+\\d+\\.\\d+' — caption may be above or below the table",
                "Find nearest 'Kaynak:' line below caption (within 500 pt) → bottom boundary",
                "Fallback (no Kaynak): cluster drawings immediately below caption by gap ≤30 pt",
                "Scan all text blocks + drawings between caption and bottom for x-extents",
                "Exclude page header/footer margins and known template box regions",
                "Crop: x_min-5, caption_y1-5, x_max+5, bottom+5",
            ],
        },
        "total_blocks": len(all_results),
        "tables": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nTotal tables : {len(all_results)}")
    print(f"Saved        → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect table blocks")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--png-base", default=str(DEFAULT_PNG))
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_base))
