#!/usr/bin/env python3
"""
attention.py — PyMuPDF color extraction for dikkat (attention) boxes.
Finds all text spans with their RGB colors, highlights non-black/non-white text.
Iterates ALL pages and saves attention box data to a single JSON file.
"""

import json
import fitz  # pymupdf
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "layer2" / "attention.json"
DEFAULT_PNG    = Path(__file__).parent / "layer2" / "attention"
PNG_DPI        = 3.0

BRAND_RED_HEX = "#A52D3B"   # rgb(165, 45, 59) — book brand color
BOX_RED_HEX   = "#ED1C24"   # rgb(237, 28, 36) — dikkat box border & triangle


def color_int_to_rgb(color_int: int) -> tuple[int, int, int]:
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8)  & 0xFF
    b =  color_int        & 0xFF
    return r, g, b


def rgb_to_hex(r, g, b) -> str:
    return f"#{r:02X}{g:02X}{b:02X}"


def is_red(r, g, b, threshold=100) -> bool:
    return r > threshold and g < threshold and b < threshold


def is_default_black(r, g, b) -> bool:
    return r < 30 and g < 30 and b < 30


def bbox_to_dict(bbox) -> dict:
    return {"x1": round(bbox[0], 2), "y1": round(bbox[1], 2),
            "x2": round(bbox[2], 2), "y2": round(bbox[3], 2)}


def rect_to_dict(rect) -> dict:
    return {"x1": round(rect.x0, 2), "y1": round(rect.y0, 2),
            "x2": round(rect.x1, 2), "y2": round(rect.y1, 2)}


def detect_attention(page):
    """Detect a dikkat (attention) block on a single page. Returns block data or None."""
    # 1. Collect all text spans
    all_spans = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                text = span["text"].strip()
                if not text:
                    continue
                r, g, b = color_int_to_rgb(span["color"])
                all_spans.append({
                    "text":  text,
                    "rgb":   [r, g, b],
                    "hex":   rgb_to_hex(r, g, b),
                    "font":  span["font"],
                    "size":  round(span["size"], 1),
                    "flags": span["flags"],
                    "bbox":  bbox_to_dict(span["bbox"]),
                })

    # 2. Collect all colored drawing paths
    drawings = []
    for path in page.get_drawings():
        stroke = path.get("color")
        fill   = path.get("fill")
        rect   = path.get("rect")
        entry  = {"rect": rect_to_dict(rect) if rect else None, "stroke": None, "fill": None}
        for label, color in [("stroke", stroke), ("fill", fill)]:
            if color and len(color) >= 3:
                r8 = int(color[0] * 255)
                g8 = int(color[1] * 255)
                b8 = int(color[2] * 255)
                if not is_default_black(r8, g8, b8) and not (r8 > 240 and g8 > 240 and b8 > 240):
                    entry[label] = {"rgb": [r8, g8, b8], "hex": rgb_to_hex(r8, g8, b8)}
        if entry["stroke"] or entry["fill"]:
            drawings.append(entry)

    # 3. Isolate the dikkat block
    dikkat_label_span = next(
        (s for s in all_spans if s["text"].strip().lower() == "dikkat"), None
    )

    dikkat_box_drawing = None
    if dikkat_label_span:
        lx = dikkat_label_span["bbox"]["x1"]
        ly = dikkat_label_span["bbox"]["y1"]
        for d in drawings:
            if d["stroke"] and d["stroke"]["hex"].upper() == BOX_RED_HEX:
                r = d["rect"]
                if r and r["x1"] <= lx <= r["x2"] and r["y1"] <= ly <= r["y2"]:
                    dikkat_box_drawing = d
                    break

    dikkat_content_spans = []
    if dikkat_box_drawing:
        bx = dikkat_box_drawing["rect"]
        for s in all_spans:
            cx = (s["bbox"]["x1"] + s["bbox"]["x2"]) / 2
            cy = (s["bbox"]["y1"] + s["bbox"]["y2"]) / 2
            if bx["x1"] <= cx <= bx["x2"] and bx["y1"] <= cy <= bx["y2"]:
                dikkat_content_spans.append(s)

    if not dikkat_label_span and not dikkat_box_drawing:
        return None

    full_text = " ".join(s["text"].replace("\xad", "") for s in dikkat_content_spans)

    return {
        "dikkat_label_span":    dikkat_label_span,
        "dikkat_box_drawing":   dikkat_box_drawing,
        "dikkat_content_spans": dikkat_content_spans,
        "full_text":            full_text,
    }


def main(pdf_path, output_path, png_base):
    doc = fitz.open(pdf_path)
    all_results = []

    for pi in range(len(doc)):
        page = doc[pi]
        result = detect_attention(page)
        if result is None:
            continue

        pw = round(page.rect.width, 2)
        ph = round(page.rect.height, 2)
        print(f"Page {pi + 1} (idx {pi})  {pw}×{ph} pt — dikkat block found")

        entry = {
            "page_index":  pi,
            "page_number": pi + 1,
            **result,
        }
        all_results.append(entry)

        # Render PNG crop
        if result["dikkat_box_drawing"]:
            br = result["dikkat_box_drawing"]["rect"]

            icon_y1 = None
            for path in page.get_drawings():
                fill = path.get("fill")
                rect = path.get("rect")
                if fill is None or rect is None:
                    continue
                r8 = int(fill[0] * 255) if len(fill) >= 3 else 0
                g8 = int(fill[1] * 255) if len(fill) >= 3 else 0
                b8 = int(fill[2] * 255) if len(fill) >= 3 else 0
                if r8 > 180 and g8 < 80 and b8 < 80 and rect.y0 < br["y1"]:
                    icon_y1 = min(icon_y1, rect.y0) if icon_y1 is not None else rect.y0

            top = (icon_y1 - 5) if icon_y1 is not None else (br["y1"] - 5)

            clip = fitz.Rect(
                br["x1"] - 5,
                top,
                br["x2"] + 5,
                br["y2"] + 5,
            )
            mat = fitz.Matrix(PNG_DPI, PNG_DPI)
            pix = page.get_pixmap(matrix=mat, clip=clip, colorspace=fitz.csRGB)
            png_out = Path(f"{png_base}_p{pi}.png")
            png_out.parent.mkdir(parents=True, exist_ok=True)
            pix.save(str(png_out))
            print(f"  PNG  → {png_out}  ({pix.width}x{pix.height} px)")

    output = {
        "source": {"pdf": str(pdf_path)},
        "color_signatures": {
            "brand_red":  {"hex": BRAND_RED_HEX, "rgb": [165, 45, 59],  "used_for": "headings, dikkat label, page numbers"},
            "box_red":    {"hex": BOX_RED_HEX,   "rgb": [237, 28, 36],  "used_for": "dikkat box border, warning triangle icon"},
        },
        "total_blocks": len(all_results),
        "attention_blocks": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nTotal blocks : {len(all_results)}")
    print(f"Saved        → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect dikkat (attention) boxes")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--png-base", default=str(DEFAULT_PNG))
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_base))
