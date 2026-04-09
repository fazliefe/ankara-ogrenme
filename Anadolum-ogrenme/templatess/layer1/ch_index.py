#!/usr/bin/env python3
"""
ch_index.py — Detect and parse chapter opener (index) pages via PyMuPDF.

Detection rules (text co-occurrence — fully deterministic):
  1. span.text matches r'^Bölüm\\s+\\d+$'         — chapter label (size≈32, brand-red)
  2. span.text.lower() == 'öğrenme çıktıları'      — learning-outcomes label
  3. span.text.startswith('Anahtar Sözcükler')      — keywords label

All three must be present on the same page.

Content extracted per page:
  - bolum_no      : chapter number (int)
  - title         : chapter title  (Swiss721BT-Roman size≈21, y≈145)
  - accent_color  : 'teal' (ch1-4) or 'brand_red' (ch5-8)
  - section_teasers: list of {number, title, outcomes[]}  (size-11 headings + size-10 items)
  - keywords      : list of keyword strings after 'Anahtar Sözcükler:'
  - toc_ref       : matching entry from layer1/index.json (bolum_no cross-reference)

Saves result to layer1/ch_index.json and per-page PNGs layer1/ch_index_p{idx}.png
"""

import json
import re
import fitz
from pathlib import Path

DEFAULT_TOC    = Path(__file__).parent / "layer1" / "index.json"
DEFAULT_OUTPUT = Path(__file__).parent / "layer1" / "ch_index.json"
DEFAULT_PNG    = Path(__file__).parent / "layer1" / "ch_index"
PNG_DPI        = 3.0

# ── colour constants ──────────────────────────────────────────────────────────
BRAND_RED  = (165,  45,  59)   # #A52D3B
TEAL       = ( 25, 147, 181)   # #1993B5
DARK       = ( 34,  31,  31)   # #221F1F
COLOUR_TOL = 25

BOLUM_RE = re.compile(r'^Bölüm\s+(\d+)$')


def color_int_to_rgb(v: int):
    return (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF


def f2rgb(c):
    if c and len(c) >= 3:
        return (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
    return None


def near(rgb, ref, tol=COLOUR_TOL):
    return all(abs(rgb[i] - ref[i]) <= tol for i in range(3))


def rgb_hex(rgb):
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def bbox_dict(b):
    return {"x1": round(b[0], 2), "y1": round(b[1], 2),
            "x2": round(b[2], 2), "y2": round(b[3], 2)}


# ── TOC cross-reference loader ────────────────────────────────────────────────

def load_toc(path: Path) -> dict:
    """Return {bolum_no: chapter_dict} from index.json, or {} if not found."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {ch["bolum_no"]: ch for ch in data.get("toc", {}).get("chapters", [])}


# ── page detection ────────────────────────────────────────────────────────────

def is_chapter_opener(page) -> bool:
    """True when all 3 text anchors are present on this page."""
    has_bolum = has_ogrenme = has_anahtar = False
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                t = span["text"].strip()
                if BOLUM_RE.match(t):
                    has_bolum = True
                if t.lower() == "öğrenme çıktıları":
                    has_ogrenme = True
                if t.startswith("Anahtar Sözcükler"):
                    has_anahtar = True
    return has_bolum and has_ogrenme and has_anahtar


# ── content parser ────────────────────────────────────────────────────────────

def parse_chapter_opener(page, toc_map: dict) -> dict:
    """Extract all structured content from a confirmed chapter opener page."""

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

    # ── Rule 1: chapter number ─────────────────────────────────────────────────
    bolum_span = next(
        (s for s in all_spans if BOLUM_RE.match(s["text"]) and s["size"] > 25),
        None,
    )
    bolum_no = int(BOLUM_RE.match(bolum_span["text"]).group(1)) if bolum_span else None

    # ── accent colour: teal for ch1-4, brand-red for ch5-8 ────────────────────
    accent_color = "teal" if (bolum_no is not None and bolum_no <= 4) else "brand_red"
    accent_rgb   = TEAL if accent_color == "teal" else BRAND_RED

    # ── chapter title: Swiss721BT-Roman size≈21, y≈145 ────────────────────────
    title_span = next(
        (s for s in all_spans
         if "Swiss721BT" in s["font"] and 19 <= s["size"] <= 23
         and 130 <= s["bbox"]["y1"] <= 165),
        None,
    )
    title = title_span["text"] if title_span else None

    # ── Rule 4: 'öğrenme çıktıları' label ─────────────────────────────────────
    ogrenme_span = next(
        (s for s in all_spans if s["text"].lower() == "öğrenme çıktıları"),
        None,
    )

    # ── section teasers: accent-color size-11 titles (y < 380) ───────────────
    # Each section block: large size-36 number + size-11 title + size-10 outcomes
    # Group by proximity: collect size-11 accent spans as section anchors
    section_title_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), accent_rgb) and 10 <= s["size"] <= 12
        and s["bbox"]["y1"] < 380
        and "Swiss721BT" in s["font"]
    ]

    # Large section numbers (size≈36)
    section_number_spans = [
        s for s in all_spans
        if (near(tuple(s["rgb"]), accent_rgb) or near(tuple(s["rgb"]), TEAL))
        and s["size"] > 30
        and s["bbox"]["y1"] < 380
    ]

    # Outcome items: size-10 dark text below each section title
    outcome_spans = [
        s for s in all_spans
        if (near(tuple(s["rgb"]), DARK) or near(tuple(s["rgb"]), BRAND_RED))
        and 9 <= s["size"] <= 11
        and "Swiss721BT" in s["font"]
        and s["bbox"]["y1"] < 380
        and s["text"] not in ("öğrenme çıktıları",)
    ]

    # ── build section teaser list ──────────────────────────────────────────────
    # Sort section titles by y then x to get reading order
    section_title_spans.sort(key=lambda s: (round(s["bbox"]["y1"] / 15), s["bbox"]["x1"]))

    # Assign large numbers to section titles by closest y
    def closest_number(title_s):
        if not section_number_spans:
            return None
        return min(section_number_spans,
                   key=lambda n: abs(n["bbox"]["y1"] - title_s["bbox"]["y1"]))

    section_teasers = []
    for ts in section_title_spans:
        num_span = closest_number(ts)
        # Outcomes: same x-column, just below section title, size 10
        outcomes = [
            o["text"] for o in outcome_spans
            if abs(o["bbox"]["x1"] - ts["bbox"]["x1"]) < 40
            and o["bbox"]["y1"] > ts["bbox"]["y1"]
        ]
        section_teasers.append({
            "number":   int(num_span["text"]) if num_span and num_span["text"].isdigit() else None,
            "title":    ts["text"],
            "outcomes": outcomes,
        })

    # ── Rule 5: keywords ──────────────────────────────────────────────────────
    anahtar_span = next(
        (s for s in all_spans if s["text"].startswith("Anahtar Sözcükler")),
        None,
    )
    anahtar_y = anahtar_span["bbox"]["y1"] if anahtar_span else 999

    # Keyword items: dark Swiss721BT-Roman size-9 on same y-rows after Anahtar line
    keyword_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), DARK) and 8 <= s["size"] <= 10
        and "Swiss721BT" in s["font"]
        and s["bbox"]["y1"] >= anahtar_y - 5
        and s["bbox"]["y1"] < anahtar_y + 50
    ]
    keywords = [s["text"] for s in sorted(keyword_spans, key=lambda s: (s["bbox"]["y1"], s["bbox"]["x1"]))]

    # ── TOC cross-reference ────────────────────────────────────────────────────
    toc_ref = toc_map.get(bolum_no) if bolum_no is not None else None

    return {
        "bolum_no":       bolum_no,
        "title":          title,
        "accent_color":   accent_color,
        "bolum_span":     bolum_span,
        "title_span":     title_span,
        "ogrenme_span":   ogrenme_span,
        "section_teasers": section_teasers,
        "keywords":       keywords,
        "toc_ref":        toc_ref,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main(pdf_path: str, toc_path: Path, output_path: Path, png_base: Path):
    doc     = fitz.open(pdf_path)
    toc_map = load_toc(toc_path)
    print(f"TOC entries loaded : {len(toc_map)} chapters")

    all_results = []

    for pi in range(len(doc)):
        page = doc[pi]
        if not is_chapter_opener(page):
            continue

        pw = round(page.rect.width,  2)
        ph = round(page.rect.height, 2)
        print(f"\nPage {pi + 1} (idx {pi})  {pw}×{ph} pt")

        data = parse_chapter_opener(page, toc_map)

        print(f"  Bölüm   : {data['bolum_no']}")
        print(f"  Title   : {data['title']}")
        print(f"  Accent  : {data['accent_color']}")
        print(f"  Sections: {len(data['section_teasers'])}")
        for s in data["section_teasers"]:
            print(f"    [{s['number']}] {s['title']}")
            for o in s["outcomes"]:
                print(f"        • {o}")
        print(f"  Keywords: {data['keywords']}")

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
            "name":        "ch_index",
            "description": "Chapter opener page with 'Bölüm N' title, learning-outcomes teaser, and keywords",
            "detection_rules": [
                "span.text matches r'^Bölüm\\s+\\d+$'",
                "span.text.lower() == 'öğrenme çıktıları'",
                "span.text.startswith('Anahtar Sözcükler')",
                "All three must co-occur on the same page",
            ],
            "color_signatures": {
                "brand_red": {"rgb": list(BRAND_RED), "hex": rgb_hex(BRAND_RED)},
                "teal":      {"rgb": list(TEAL),      "hex": rgb_hex(TEAL)},
            },
        },
        "total_pages": len(all_results),
        "ch_index_pages": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nTotal pages  : {len(all_results)}")
    print(f"Saved        → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect chapter opener pages")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--toc", default=str(DEFAULT_TOC), help="Path to index.json from book_index")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON path")
    ap.add_argument("--png-base", default=str(DEFAULT_PNG), help="PNG base path")
    args = ap.parse_args()
    main(args.pdf, Path(args.toc), Path(args.output), Path(args.png_base))
