#!/usr/bin/env python3
"""
definition.py — Detect orange-tick / teal-border definition boxes via PyMuPDF.

Template signature:
  - Box border  : teal stroke  rgb(67, 151, 166)  #4397A6
  - Tick icon   : orange fill  rgb(247, 148, 50)  #F79432
  - Header bar  : gold fill    rgb(248, 196, 103) #F8C467  (optional)

Iterates ALL pages and saves result to a single JSON file.
"""

import json
import fitz
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "layer2" / "definition.json"
DEFAULT_PNG    = Path(__file__).parent / "layer2" / "definition"
PNG_DPI        = 3.0

# ── colour thresholds ────────────────────────────────────────────────────────
TEAL_REF        = (67,  151, 166)   # box border stroke
ORANGE_REF      = (247, 148, 50)    # tick fill
GOLD_REF        = (248, 196, 103)   # gold header bar fill
LIGHT_HEADER_REF = (241, 225, 185)  # light yellow header background (topmost element)
COLOUR_TOL      = 25                # ±tolerance per channel


def f2rgb(c) -> tuple[int, int, int] | None:
    """PyMuPDF float-tuple (0-1) → int tuple (0-255)."""
    if c and len(c) >= 3:
        return (int(c[0]*255), int(c[1]*255), int(c[2]*255))
    return None


def near(rgb, ref, tol=COLOUR_TOL) -> bool:
    return all(abs(rgb[i] - ref[i]) <= tol for i in range(3))


def rgb_hex(rgb) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def color_int_to_rgb(v: int) -> tuple[int, int, int]:
    return (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF


def rect_dict(r) -> dict:
    return {"x1": round(r.x0, 2), "y1": round(r.y0, 2),
            "x2": round(r.x1, 2), "y2": round(r.y1, 2)}


def bbox_dict(b) -> dict:
    return {"x1": round(b[0], 2), "y1": round(b[1], 2),
            "x2": round(b[2], 2), "y2": round(b[3], 2)}


def spans_inside(all_spans: list, box: dict) -> list:
    """Return spans whose centre point falls inside the box."""
    result = []
    for s in all_spans:
        cx = (s["bbox"]["x1"] + s["bbox"]["x2"]) / 2
        cy = (s["bbox"]["y1"] + s["bbox"]["y2"]) / 2
        if box["x1"] <= cx <= box["x2"] and box["y1"] <= cy <= box["y2"]:
            result.append(s)
    return result


def find_definition_boxes(page) -> list[dict]:
    """
    Scan all drawing paths and group them into definition boxes.
    A definition box = a teal-bordered rect that has an orange-tick fill nearby.
    """
    drawings = page.get_drawings()

    teal_rects    = []   # candidate box borders
    orange_fills  = []   # tick icons
    gold_fills    = []   # gold header bar fills
    light_headers = []   # light yellow header backgrounds (topmost)

    for path in drawings:
        stroke = f2rgb(path.get("color"))
        fill   = f2rgb(path.get("fill"))
        rect   = path.get("rect")
        if rect is None:
            continue

        if stroke and near(stroke, TEAL_REF):
            teal_rects.append(rect)
        if fill and near(fill, ORANGE_REF):
            orange_fills.append(rect)
        if fill and near(fill, GOLD_REF):
            gold_fills.append(rect)
        if fill and near(fill, LIGHT_HEADER_REF):
            light_headers.append(rect)

    boxes = []
    for box_rect in teal_rects:
        tick = None
        for orect in orange_fills:
            if (box_rect.x0 - 10 <= orect.x0 <= box_rect.x1 + 10 and
                    box_rect.y0 - 30 <= orect.y0 <= box_rect.y1):
                tick = orect
                break

        header = None
        for grect in gold_fills:
            if (box_rect.x0 <= grect.x0 <= box_rect.x1 and
                    box_rect.y0 - 30 <= grect.y0 <= box_rect.y1):
                header = grect
                break

        light_header = None
        for lrect in light_headers:
            if (box_rect.x0 <= lrect.x0 <= box_rect.x1 and
                    box_rect.y0 - 30 <= lrect.y0 <= box_rect.y1):
                light_header = lrect
                break

        boxes.append({
            "box_rect":          rect_dict(box_rect),
            "tick_rect":         rect_dict(tick)         if tick         else None,
            "header_rect":       rect_dict(header)       if header       else None,
            "light_header_rect": rect_dict(light_header) if light_header else None,
            "border_color": {"rgb": list(TEAL_REF),   "hex": rgb_hex(TEAL_REF)},
            "tick_color":   {"rgb": list(ORANGE_REF), "hex": rgb_hex(ORANGE_REF)},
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
                    "text":  t,
                    "rgb":   [r, g, b],
                    "hex":   rgb_hex((r, g, b)),
                    "font":  span["font"],
                    "size":  round(span["size"], 1),
                    "flags": span["flags"],
                    "bold":  bool(span["flags"] & (1 << 4)),
                    "italic":bool(span["flags"] & (1 << 1)),
                    "bbox":  bbox_dict(span["bbox"]),
                })
    return all_spans


def main(pdf_path, output_path, png_base):
    doc = fitz.open(pdf_path)
    all_results = []

    for pi in range(len(doc)):
        page = doc[pi]

        def_boxes = find_definition_boxes(page)
        if not def_boxes:
            continue

        all_spans = collect_spans(page)
        pw = round(page.rect.width, 2)
        ph = round(page.rect.height, 2)
        print(f"Page {pi + 1} (idx {pi})  ({pw} x {ph} pt) — {len(def_boxes)} definition box(es)")

        enriched = []
        for box in def_boxes:
            content = spans_inside(all_spans, box["box_rect"])
            full_text = " ".join(s["text"].replace("\xad", "") for s in content)
            enriched.append({**box, "content_spans": content, "full_text": full_text})
            print(f"  box {box['box_rect']}  → {len(content)} spans")

        for i, box in enumerate(enriched):
            entry = {
                "page_index":  pi,
                "page_number": pi + 1,
                **box,
            }
            all_results.append(entry)

            br = box["box_rect"]
            candidates = {"box_y1": br["y1"]}
            if box.get("header_rect"):
                candidates["header_rect_y1"] = box["header_rect"]["y1"]
            if box.get("tick_rect"):
                candidates["tick_rect_y1"] = box["tick_rect"]["y1"]
            if box.get("light_header_rect"):
                candidates["light_header_rect_y1"] = box["light_header_rect"]["y1"]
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
            "name": "definition_box",
            "description": "Teal-bordered definition box with orange tick icon",
            "color_signatures": {
                "border_teal":  {"rgb": list(TEAL_REF),   "hex": rgb_hex(TEAL_REF)},
                "tick_orange":  {"rgb": list(ORANGE_REF), "hex": rgb_hex(ORANGE_REF)},
                "header_gold":  {"rgb": list(GOLD_REF),   "hex": rgb_hex(GOLD_REF)},
            },
            "detection_rules": [
                "Find drawing path with stroke color near rgb(67,151,166)",
                "Verify an orange fill near rgb(247,148,50) exists within or just above the box",
                "Collect all text spans whose centre falls inside the box rect",
            ],
        },
        "total_blocks": len(all_results),
        "definition_boxes": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nTotal blocks : {len(all_results)}")
    print(f"Saved        → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect definition boxes")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--png-base", default=str(DEFAULT_PNG))
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_base))
