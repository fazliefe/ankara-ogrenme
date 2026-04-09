#!/usr/bin/env python3
"""
relate_life.py — Detect and parse "Yaşamla İlişkilendir" blocks via PyMuPDF.

Template signature:
  - "Yaşamla İlişkilendir" heading  : brand-red #A52D3B  Swiss721BT-Roman  size≈15
  - Teal heading box                : stroke or fill #1993B5, area > 5000 pt² (start-page only)
  - Content background              : fill #D1D8C2 (sage green-grey), area > 50000 pt²
    This is the PRIMARY detection color for continuation pages.

Multi-page detection:
  START page  — has the "Yaşamla İlişkilendir" heading span (size ≥ 13)
  CONT page   — no heading; D1D8C2 block starts near top (y0 < 100);
                immediately follows a START or CONT page of the same block

Each logical block is saved as one JSON entry with page_indices: [start, ...]
One PNG crop is saved per physical page in the block.

Crop rules:
  start page: top = teal_rect.y0 − 5,  bottom = content_rect.y1 + 5
  cont page : top = content_rect.y0 − 5, bottom = content_rect.y1 + 5
  left/right: content_rect x bounds ± 5

Saves result to layer2/relate_life.json
Saves PNG crops   to layer2/relate_life_p{page_index}.png
"""

import json
import fitz
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "relate_life.json"
DEFAULT_PNG    = Path(__file__).parent
PNG_DPI        = 3.0

# ── colour constants ───────────────────────────────────────────────────────────
BRAND_RED  = (165,  45,  59)   # #A52D3B
TEAL       = ( 25, 147, 181)   # #1993B5  — heading box stroke / fill
CONTENT_BG = (209, 216, 194)   # #D1D8C2  — article content block fill (primary detector)
DARK       = ( 34,  31,  31)   # #221F1F
COLOUR_TOL = 20

HEADING_TEXT     = "Yaşamla İlişkilendir"   # exact match — Turkish İ encodes differently on .lower()
HEADING_MIN_SIZE = 13                        # filters user-guide legend (sz=10)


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


def bbox_dict(r):
    """Accept fitz.Rect or a 4-tuple."""
    if hasattr(r, "x0"):
        return {"x1": round(r.x0, 2), "y1": round(r.y0, 2),
                "x2": round(r.x1, 2), "y2": round(r.y1, 2)}
    return {"x1": round(r[0], 2), "y1": round(r[1], 2),
            "x2": round(r[2], 2), "y2": round(r[3], 2)}


# ── per-page geometry scan ─────────────────────────────────────────────────────

def scan_page(page) -> dict:
    """Return heading presence and key rect geometry for this page."""
    has_heading  = False
    heading_span = None
    teal_rect    = None
    content_rect = None

    # Spans
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                if (span["text"].strip() == HEADING_TEXT
                        and span["size"] >= HEADING_MIN_SIZE):
                    has_heading = True
                    r, g, b = color_int_to_rgb(span["color"])
                    heading_span = {
                        "text": span["text"].strip(),
                        "rgb":  [r, g, b],
                        "font": span["font"],
                        "size": round(span["size"], 1),
                        "bbox": bbox_dict(span["bbox"]),
                    }

    # Drawings
    for path in page.get_drawings():
        fill   = f2rgb(path.get("fill"))
        stroke = f2rgb(path.get("color"))
        rect   = path.get("rect")
        if rect is None:
            continue
        area = (rect.x1 - rect.x0) * (rect.y1 - rect.y0)

        # Teal heading box (START pages only)
        if area > 5000 and (
            (stroke and near(stroke, TEAL)) or
            (fill   and near(fill,   TEAL))
        ):
            teal_rect = rect

        # Content background block
        if fill and near(fill, CONTENT_BG) and area > 50000:
            content_rect = rect

    return {
        "has_heading":  has_heading,
        "heading_span": heading_span,
        "teal_rect":    teal_rect,
        "content_rect": content_rect,
    }


# ── content extraction ─────────────────────────────────────────────────────────

def extract_content(page, content_y0: float) -> dict:
    """
    Extract article title, body text, and source line from the content area.
    content_y0 is the top of the D1D8C2 block (spans above this are the heading area).
    """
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
                    "text": t,
                    "rgb":  [r, g, b],
                    "font": span["font"],
                    "size": round(span["size"], 1),
                    "bbox": bbox_dict(span["bbox"]),
                })

    # Chapter number: white ArialMT size≈22
    chapter_no_span = next(
        (s for s in all_spans
         if near(tuple(s["rgb"]), (255, 255, 255)) and "Arial" in s["font"]
         and s["size"] > 18 and s["text"].isdigit()),
        None,
    )

    # Article title: first AGaramondPro-Italic span in content area
    title_span = next(
        (s for s in all_spans
         if "AGaramondPro-Italic" in s["font"] and near(tuple(s["rgb"]), DARK)
         and s["bbox"]["y1"] >= content_y0),
        None,
    )

    # Body text: AGaramondPro-Regular (dark) in content area, excluding "Kaynak:"
    body_spans = sorted(
        [s for s in all_spans
         if "AGaramondPro-Regular" in s["font"] and near(tuple(s["rgb"]), DARK)
         and s["bbox"]["y1"] >= content_y0
         and s["text"] != "Kaynak:"],
        key=lambda s: (round(s["bbox"]["y1"] / 10), s["bbox"]["x1"]),
    )
    body_text = " ".join(s["text"].replace("\xad", "") for s in body_spans)

    # Source: AGaramondPro-Bold "Kaynak:" label
    kaynak = next((s for s in all_spans if s["text"] == "Kaynak:"), None)
    source_text = None
    if kaynak:
        ky = kaynak["bbox"]["y1"]
        src_parts = sorted(
            [s for s in all_spans
             if "AGaramondPro" in s["font"] and near(tuple(s["rgb"]), DARK)
             and ky - 5 <= s["bbox"]["y1"] <= ky + 60
             and s["text"] != "Kaynak:"],
            key=lambda s: (s["bbox"]["y1"], s["bbox"]["x1"]),
        )
        source_text = " ".join(s["text"] for s in src_parts)

    return {
        "chapter_no": int(chapter_no_span["text"]) if chapter_no_span else None,
        "title":      title_span["text"] if title_span else None,
        "body_text":  body_text,
        "source":     source_text,
    }


# ── block grouper ──────────────────────────────────────────────────────────────

def find_blocks(doc) -> list[list[int]]:
    """
    Return list of blocks, each block = list of consecutive page indices.
    START: page has 'Yaşamla İlişkilendir' heading (size ≥ 13).
    CONT : next page has D1D8C2 block starting at y0 < 100, no own heading.
    """
    # Pre-scan all pages once
    scans = {pi: scan_page(doc[pi]) for pi in range(len(doc))}

    start_pages = [pi for pi, s in scans.items() if s["has_heading"]]

    blocks = []
    for sp in sorted(start_pages):
        pages = [sp]
        cur = sp
        while True:
            nxt = cur + 1
            if nxt >= len(doc):
                break
            ns = scans.get(nxt, {})
            cr = ns.get("content_rect")
            # Continuation: no heading, D1D8C2 block starts near top
            if cr and not ns.get("has_heading") and cr.y0 < 100:
                pages.append(nxt)
                cur = nxt
            else:
                break
        blocks.append(pages)

    return blocks, scans


# ── main ───────────────────────────────────────────────────────────────────────

def main(pdf_path, output_path, png_dir):
    doc = fitz.open(pdf_path)
    blocks, scans = find_blocks(doc)

    all_results = []

    for block_pages in blocks:
        sp    = block_pages[0]
        s0    = scans[sp]
        tr    = s0["teal_rect"]
        cr0   = s0["content_rect"]

        content_y0 = cr0.y0 if cr0 else 0

        first_content = extract_content(doc[sp], content_y0)

        print(f"\nBlock  pages={block_pages}")
        print(f"  Chapter : {first_content['chapter_no']}")
        print(f"  Title   : {first_content['title']}")
        print(f"  Body    : {first_content['body_text'][:80]}…")
        print(f"  Source  : {first_content['source']}")

        page_crops = []
        for pi in block_pages:
            s    = scans[pi]
            tr_p = s["teal_rect"]
            cr_p = s["content_rect"]

            if pi == sp:
                top  = (tr_p.y0 if tr_p else cr_p.y0) - 5
            else:
                top  = cr_p.y0 - 5

            bottom = cr_p.y1 + 5 if cr_p else doc[pi].rect.height
            left   = (min(tr_p.x0 if tr_p else cr_p.x0, cr_p.x0 if cr_p else 0)) - 5
            right  = (max(tr_p.x1 if tr_p else cr_p.x1, cr_p.x1 if cr_p else doc[pi].rect.width)) + 5

            clip = fitz.Rect(left, top, right, bottom)

            mat = fitz.Matrix(PNG_DPI, PNG_DPI)
            pix = doc[pi].get_pixmap(matrix=mat, clip=clip, colorspace=fitz.csRGB)
            out = png_dir / f"relate_life_p{pi}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            pix.save(str(out))
            print(f"  PNG p{pi} → {out.name}  ({pix.width}×{pix.height} px)")

            page_crops.append({
                "page_index":  pi,
                "page_number": pi + 1,
                "page_role":   "start" if pi == sp else "continuation",
                "clip":        bbox_dict(clip),
            })

        result = {
            "page_indices":  block_pages,
            "page_numbers":  [pi + 1 for pi in block_pages],
            **first_content,
            "pages": page_crops,
        }
        all_results.append(result)

    output = {
        "source": {"pdf": str(pdf_path)},
        "template": {
            "name":        "relate_life",
            "description": "Real-world case study block ('Yaşamla İlişkilendir') with article title, body text, and source citation",
            "detection_rules": [
                f"START: span['text'].strip() == '{HEADING_TEXT}'  AND  span['size'] >= {HEADING_MIN_SIZE}",
                "CONT : no heading; fill=#D1D8C2 block starts at y0 < 100; immediately follows START or CONT page",
            ],
            "color_signatures": {
                "brand_red":  {"rgb": list(BRAND_RED),  "hex": rgb_hex(BRAND_RED)},
                "teal":       {"rgb": list(TEAL),        "hex": rgb_hex(TEAL)},
                "content_bg": {"rgb": list(CONTENT_BG),  "hex": rgb_hex(CONTENT_BG)},
            },
        },
        "total_blocks":       len(all_results),
        "relate_life_blocks": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nTotal blocks : {len(all_results)}")
    print(f"Saved        → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect relate-life blocks")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--png-dir", default=str(DEFAULT_PNG))
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_dir))
