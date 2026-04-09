#!/usr/bin/env python3
"""
ch_sum.py — Detect and parse "öğrenme çıktıları ve bölüm özeti" summary pages via PyMuPDF.

Detection rule (single text match — fully deterministic):
  span.text.lower() == 'öğrenme çıktıları ve bölüm özeti'

Content extracted per page:
  - chapter_no    : white ArialMT size≈22 span in top-right corner
  - heading_span  : the detection anchor span
  - outcome_badge : {number, description, section_title}
      number        — white Skia-Regular size≈15 (large outcome number)
      description   — dark Skia-Regular size≈9.5 lines (what the student will learn)
      section_title — white Skia-Regular size≈9.5 (section name)
  - summary_text  : concatenated AGaramondPro size≈10 body paragraphs

Saves result to layer1/ch_sum.json and per-page PNGs layer1/ch_sum_p{idx}.png
"""

import json
import fitz
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "layer1" / "ch_sum.json"
DEFAULT_PNG    = Path(__file__).parent / "layer1" / "ch_sum"
PNG_DPI        = 3.0

# ── colour constants ──────────────────────────────────────────────────────────
BRAND_RED  = (165,  45,  59)   # #A52D3B
WHITE      = (255, 255, 255)
DARK       = ( 34,  31,  31)   # #221F1F
COLOUR_TOL = 25

HEADING_TEXT = "öğrenme çıktıları ve bölüm özeti"


def color_int_to_rgb(v: int):
    return (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF


def near(rgb, ref, tol=COLOUR_TOL):
    return all(abs(rgb[i] - ref[i]) <= tol for i in range(3))


def rgb_hex(rgb):
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def bbox_dict(b):
    return {"x1": round(b[0], 2), "y1": round(b[1], 2),
            "x2": round(b[2], 2), "y2": round(b[3], 2)}


# ── page detection ────────────────────────────────────────────────────────────

def is_ch_sum(page) -> bool:
    """True when the heading span is present on this page."""
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                if span["text"].strip().lower() == HEADING_TEXT:
                    return True
    return False


# ── content parser ────────────────────────────────────────────────────────────

def parse_ch_sum(page) -> dict:
    """Extract structured content from a confirmed ch_sum page."""

    # ── collect all spans ─────────────────────────────────────────────────────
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
                    "bbox":  bbox_dict(span["bbox"]),
                })

    # ── chapter number: white ArialMT size≈22 in corner ──────────────────────
    chapter_no_span = next(
        (s for s in all_spans
         if near(tuple(s["rgb"]), WHITE) and "Arial" in s["font"]
         and s["size"] > 18 and s["text"].isdigit()),
        None,
    )
    chapter_no = int(chapter_no_span["text"]) if chapter_no_span else None

    # ── heading span ──────────────────────────────────────────────────────────
    heading_span = next(
        (s for s in all_spans if s["text"].lower() == HEADING_TEXT),
        None,
    )
    heading_y = heading_span["bbox"]["y1"] if heading_span else 120

    # ── outcome badge ─────────────────────────────────────────────────────────
    # Large outcome number: white Skia-Regular size≈15, above heading
    outcome_number_span = next(
        (s for s in all_spans
         if near(tuple(s["rgb"]), WHITE) and "Skia" in s["font"]
         and s["size"] > 12 and s["text"].isdigit()
         and s["bbox"]["y1"] < heading_y),
        None,
    )

    # Outcome description: dark Skia-Regular size≈9.5, above heading
    description_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), DARK) and "Skia" in s["font"]
        and 8 <= s["size"] <= 11
        and s["bbox"]["y1"] < heading_y
    ]
    description_spans.sort(key=lambda s: s["bbox"]["y1"])
    description = " ".join(s["text"] for s in description_spans)

    # Section title: white Skia-Regular size≈9.5, below heading
    section_title_span = next(
        (s for s in all_spans
         if near(tuple(s["rgb"]), WHITE) and "Skia" in s["font"]
         and s["size"] < 12
         and s["bbox"]["y1"] > heading_y),
        None,
    )

    outcome_badge = {
        "number":        outcome_number_span["text"] if outcome_number_span else None,
        "description":   description,
        "section_title": section_title_span["text"] if section_title_span else None,
    }

    # ── summary body text: AGaramondPro size≈10 ──────────────────────────────
    summary_spans = [
        s for s in all_spans
        if "AGaramondPro" in s["font"] and 9 <= s["size"] <= 11
    ]
    summary_spans.sort(key=lambda s: (round(s["bbox"]["y1"] / 10), s["bbox"]["x1"]))
    summary_text = " ".join(s["text"].replace("\xad", "") for s in summary_spans)

    return {
        "chapter_no":    chapter_no,
        "heading_span":  heading_span,
        "outcome_badge": outcome_badge,
        "summary_text":  summary_text,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main(pdf_path: str, output_path: Path, png_base: Path):
    doc = fitz.open(pdf_path)

    all_results = []

    for pi in range(len(doc)):
        page = doc[pi]
        if not is_ch_sum(page):
            continue

        pw = round(page.rect.width,  2)
        ph = round(page.rect.height, 2)
        print(f"\nPage {pi + 1} (idx {pi})  {pw}×{ph} pt")

        data = parse_ch_sum(page)

        print(f"  Chapter     : {data['chapter_no']}")
        print(f"  Badge no    : {data['outcome_badge']['number']}")
        print(f"  Description : {data['outcome_badge']['description'][:80]}")
        print(f"  Section     : {data['outcome_badge']['section_title']}")
        print(f"  Summary     : {data['summary_text'][:80]}…")

        result = {
            "page_index":  pi,
            "page_number": pi + 1,
            **data,
        }
        all_results.append(result)

        # ── PNG — full page ────────────────────────────────────────────────────
        mat = fitz.Matrix(PNG_DPI, PNG_DPI)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        out = png_base.parent / f"{png_base.name}_p{pi}.png"
        pix.save(str(out))
        print(f"  PNG  → {out.name}  ({pix.width}×{pix.height} px)")

    # ── build output JSON ──────────────────────────────────────────────────────
    output = {
        "source": {"pdf": pdf_path},
        "template": {
            "name":        "ch_sum",
            "description": "Chapter summary page with learning outcome badge and section summary text",
            "detection_rules": [
                "span.text.lower() == 'öğrenme çıktıları ve bölüm özeti'",
            ],
            "color_signatures": {
                "brand_red": {"rgb": list(BRAND_RED), "hex": rgb_hex(BRAND_RED)},
            },
        },
        "total_pages":    len(all_results),
        "ch_sum_pages":   all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nTotal pages  : {len(all_results)}")
    print(f"Saved        → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect chapter summary pages")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON path")
    ap.add_argument("--png-base", default=str(DEFAULT_PNG), help="PNG base path")
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_base))
