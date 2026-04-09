#!/usr/bin/env python3
"""
internet.py — Detect green-bordered "internet" link boxes via PyMuPDF.

Template signature:
  - Box border    : green stroke  rgb(28, 162, 73)   #1CA249
  - Icon container: green stroke + white fill (hand/cursor icon, just above box)
  - Label text    : "internet"  rgb(165, 45, 59)    #A52D3B  (brand red)

Iterates ALL pages and saves result to a single JSON file.
"""

import json
import fitz
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "layer2" / "internet.json"
DEFAULT_PNG    = Path(__file__).parent / "layer2" / "internet"
PNG_DPI        = 3.0

# ── colour signatures ────────────────────────────────────────────────────────
GREEN_REF      = (28,  162, 73)   # box border + icon container stroke
BRAND_RED_REF  = (165, 45,  59)   # "internet" label
COLOUR_TOL     = 25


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


def spans_inside(all_spans, box):
    """Return spans whose centre falls inside box dict {x1,y1,x2,y2}."""
    result = []
    for s in all_spans:
        cx = (s["bbox"]["x1"] + s["bbox"]["x2"]) / 2
        cy = (s["bbox"]["y1"] + s["bbox"]["y2"]) / 2
        if box["x1"] <= cx <= box["x2"] and box["y1"] <= cy <= box["y2"]:
            result.append(s)
    return result


def find_internet_boxes(page):
    """
    Scan drawing paths and group into internet boxes.

    An internet box consists of:
      1. A large green-stroked rect  → main content box
      2. A smaller green-stroked rect with white fill above it → icon container
    The "internet" label text falls between the icon container and the main box.
    """
    drawings = page.get_drawings()

    green_stroked = []   # all rects with green stroke
    for path in drawings:
        stroke = f2rgb(path.get("color"))
        fill   = f2rgb(path.get("fill"))
        rect   = path.get("rect")
        if rect is None:
            continue
        if stroke and near(stroke, GREEN_REF):
            w = rect.x1 - rect.x0
            h = rect.y1 - rect.y0
            green_stroked.append({
                "rect":  rect,
                "fill":  fill,
                "area":  w * h,
            })

    content_rects = [g for g in green_stroked if g["area"] >= 2000]
    icon_rects    = [g for g in green_stroked if g["area"] <  2000]

    boxes = []
    for cr in content_rects:
        box_rect = cr["rect"]

        icon = None
        for ir in icon_rects:
            ir_r = ir["rect"]
            horiz_ok = not (ir_r.x1 < box_rect.x0 or ir_r.x0 > box_rect.x1)
            vert_ok  = (box_rect.y0 - 60) <= ir_r.y0 <= (box_rect.y0 + 10)
            if horiz_ok and vert_ok:
                icon = ir_r
                break

        search_y0 = (icon.y0 - 5) if icon else (box_rect.y0 - 30)
        search_box = {
            "x1": box_rect.x0, "y1": search_y0,
            "x2": box_rect.x1, "y2": box_rect.y1,
        }

        boxes.append({
            "box_rect":       rect_dict(box_rect),
            "icon_rect":      rect_dict(icon) if icon else None,
            "search_box":     search_box,
            "border_color":   {"rgb": list(GREEN_REF),     "hex": rgb_hex(GREEN_REF)},
            "label_color":    {"rgb": list(BRAND_RED_REF), "hex": rgb_hex(BRAND_RED_REF)},
        })

    return boxes


def collect_spans(page) -> list:
    """Collect all text spans from a page."""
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
    return all_spans


def main(pdf_path, output_path, png_base):
    doc = fitz.open(pdf_path)
    all_results = []

    for pi in range(len(doc)):
        page = doc[pi]

        inet_boxes = find_internet_boxes(page)
        if not inet_boxes:
            continue

        all_spans = collect_spans(page)
        pw = round(page.rect.width, 2)
        ph = round(page.rect.height, 2)
        print(f"Page {pi + 1} (idx {pi})  ({pw} x {ph} pt) — {len(inet_boxes)} internet box(es)")

        enriched = []
        for box in inet_boxes:
            all_content = spans_inside(all_spans, box["search_box"])
            label_spans   = [s for s in all_content if s["text"].strip().lower() == "internet"]
            content_spans = [s for s in all_content if s["text"].strip().lower() != "internet"]
            full_text = " ".join(s["text"].replace("\xad", "") for s in content_spans)

            enriched.append({
                **{k: v for k, v in box.items() if k != "search_box"},
                "label_span":    label_spans[0] if label_spans else None,
                "content_spans": content_spans,
                "full_text":     full_text,
            })

        for i, box in enumerate(enriched):
            entry = {
                "page_index":  pi,
                "page_number": pi + 1,
                **box,
            }
            all_results.append(entry)

            br = box["box_rect"]
            candidates = {"box_y1": br["y1"]}
            if box.get("icon_rect"):
                candidates["icon_rect_y1"] = box["icon_rect"]["y1"]
            chosen_key = min(candidates, key=candidates.get)
            top = candidates[chosen_key] - 5

            clip = fitz.Rect(
                br["x1"] - 5,
                top,
                br["x2"] + 5,
                br["y2"] + 5,
            )
            mat = fitz.Matrix(PNG_DPI, PNG_DPI)
            pix = page.get_pixmap(matrix=mat, clip=clip, colorspace=fitz.csRGB)
            png_out = Path(f"{png_base}_p{pi}_{i}.png")
            png_out.parent.mkdir(parents=True, exist_ok=True)
            pix.save(str(png_out))
            print(f"  PNG  → {png_out}  ({pix.width}x{pix.height} px)")

    output = {
        "source": {"pdf": str(pdf_path)},
        "template": {
            "name":        "internet_box",
            "description": "Green-bordered internet reference box with hand/cursor icon",
            "color_signatures": {
                "border_green": {"rgb": list(GREEN_REF),     "hex": rgb_hex(GREEN_REF)},
                "label_red":    {"rgb": list(BRAND_RED_REF), "hex": rgb_hex(BRAND_RED_REF)},
            },
            "detection_rules": [
                "Find large drawing path with stroke color near rgb(28,162,73) — main content box",
                "Find smaller green-stroked rect above the main box — icon container",
                "Collect text spans inside expanded region (icon top → box bottom)",
                "Span with text 'internet' (brand red) = label; remaining = content",
            ],
        },
        "total_blocks": len(all_results),
        "internet_boxes": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nTotal blocks : {len(all_results)}")
    print(f"Saved        → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect internet boxes")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--png-base", default=str(DEFAULT_PNG))
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_base))
