#!/usr/bin/env python3
"""
index.py — Detect and parse the "İçindekiler" (Table of Contents) via PyMuPDF.

Detection rules:
  1. Find the page containing a brand-red rgb(165,45,59) span with text "İçindekiler"
     in font Swiss721BT-Roman (unique to this heading).
  2. Collect all TOC pages: any page carrying white ArialMT "BÖLÜM N" text inside a
     teal-filled rect (stroke+fill #1993B5).
  3. Each TOC page holds two chapter cards side-by-side (left / right column):
       - Teal fill bar: "BÖLÜM N" in white ArialMT size-11
       - Chapter title: brand-red Skia-Regular size-11 text to the right of the fill bar
       - Entries: Skia-Regular size-10 below the card, in the same column x-range
         brand-red → section level;  dark rgb(34,31,31) → subsection level
  4. Page numbers are extracted from entry spans via:
       - Inline tab:   "… text … \\t 42"
       - Dot-run end:  "… text ……… 42"
       - Standalone:   separate span containing only a number on the same y-row

Saves result to layer1/index.json and per-page PNGs layer1/index_p{N}.png
"""

import json
import re
import fitz
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "layer1" / "index.json"
DEFAULT_PNG    = Path(__file__).parent / "layer1" / "index"
PNG_DPI        = 3.0

# ── colour constants ──────────────────────────────────────────────────────────
BRAND_RED = (165, 45,  59)
TEAL      = (25,  147, 181)
WHITE     = (255, 255, 255)
DARK      = (34,  31,  31)
COLOUR_TOL = 25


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


# ── text helpers ──────────────────────────────────────────────────────────────

def clean_entry_text(text: str) -> str:
    """Strip dot leaders, tab, trailing number from an entry text."""
    # Remove everything from the first em-space or dot-run onward
    t = re.split(r"[\u2001\u2002]", text)[0]
    t = re.split(r"\.{2,}", t)[0]
    t = t.rstrip(". \t")
    return t.strip()


def extract_page_num(text: str):
    """Return the page number embedded in an entry span, or None."""
    # Tab + number:  "… \t 42"
    m = re.search(r"\t\s*(\d+)", text)
    if m:
        return int(m.group(1))
    # Dot-run then number at end: "……… 42"
    m = re.search(r"\.{2,}\s*(\d+)\s*$", text)
    if m:
        return int(m.group(1))
    # Standalone number span
    m = re.fullmatch(r"\s*(\d+)\s*", text)
    if m:
        return int(m.group(1))
    return None


# ── TOC discovery ─────────────────────────────────────────────────────────────

def find_toc_pages(doc) -> tuple[int | None, list[int]]:
    """Return (icindekiler_page_index, [toc_page_indices])."""
    icindekiler_page = None
    toc_pages        = []

    for pi in range(min(30, len(doc))):
        page = doc[pi]
        has_bolum = False
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    t   = span["text"].strip()
                    r, g, b = color_int_to_rgb(span["color"])
                    if t == "İçindekiler" and near((r, g, b), BRAND_RED):
                        icindekiler_page = pi
                    if (re.match(r"^BÖLÜM\s+\d+$", t)
                            and r > 200 and g > 200 and b > 200):
                        has_bolum = True
        if has_bolum:
            toc_pages.append(pi)

    return icindekiler_page, toc_pages


# ── page span collector ───────────────────────────────────────────────────────

def collect_spans(page) -> list[dict]:
    spans = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                t = span["text"].strip()
                if not t:
                    continue
                r, g, b = color_int_to_rgb(span["color"])
                spans.append({
                    "text": t,
                    "rgb":  (r, g, b),
                    "font": span["font"],
                    "size": round(span["size"], 1),
                    "x0":   span["bbox"][0],
                    "y0":   span["bbox"][1],
                    "x1":   span["bbox"][2],
                    "y1":   span["bbox"][3],
                })
    return spans


# ── entry parser ──────────────────────────────────────────────────────────────

def parse_entries(entry_spans: list[dict]) -> list[dict]:
    """
    Group raw size-10 spans into hierarchical TOC entries.

    Level detection:
      - brand-red rgb(165,45,59)  → section   (flush with column margin)
      - dark      rgb(34,31,31)   → subsection (indented ~14 pt)

    Returns a list of section dicts, each with a "children" list of subsections.
    Multi-line entries (continuation lines before the page number) are merged.
    """
    if not entry_spans:
        return []

    # Group into y-rows (±3 pt tolerance)
    rows: list[list[dict]] = []
    for s in sorted(entry_spans, key=lambda x: (round(x["y0"]), x["x0"])):
        if rows and abs(s["y0"] - rows[-1][0]["y0"]) < 3:
            rows[-1].append(s)
        else:
            rows.append([s])

    # First pass: resolve rows into flat logical entries (handle multi-line)
    flat: list[dict] = []
    acc_texts: list[str] = []
    acc_level: str | None = None

    for row in rows:
        row_text = " ".join(s["text"] for s in row)
        level    = "section" if near(row[0]["rgb"], BRAND_RED) else "subsection"
        page_num = extract_page_num(row_text)

        if acc_level is None:
            acc_level = level
        acc_texts.append(row_text)

        if page_num is not None:
            combined = " ".join(acc_texts)
            clean    = clean_entry_text(combined)
            if clean:
                flat.append({"text": clean, "page": page_num, "level": acc_level})
            acc_texts = []
            acc_level = None

    # Second pass: build hierarchy — subsections become children of their parent section
    result: list[dict] = []
    current_section: dict | None = None

    for entry in flat:
        if entry["level"] == "section":
            current_section = {
                "text":     entry["text"],
                "page":     entry["page"],
                "children": [],
            }
            result.append(current_section)
        else:  # subsection
            child = {"text": entry["text"], "page": entry["page"]}
            if current_section is not None:
                current_section["children"].append(child)
            else:
                # Orphan subsection — promote to top level
                result.append({"text": entry["text"], "page": entry["page"], "children": []})

    return result


# ── main chapter parser ───────────────────────────────────────────────────────

def parse_toc_page(page, page_index: int) -> list[dict]:
    """Parse one TOC page and return a list of chapter dicts."""
    all_spans = collect_spans(page)

    # Find teal fill bars and outer card borders from drawings
    fill_rects  = []   # BÖLÜM tab: stroke+fill teal, area > 100
    outer_rects = []   # card border: stroke teal, no teal fill, area > 3000

    for path in page.get_drawings():
        stroke = f2rgb(path.get("color"))
        fill   = f2rgb(path.get("fill"))
        rect   = path.get("rect")
        if rect is None:
            continue
        area = (rect.x1 - rect.x0) * (rect.y1 - rect.y0)
        if stroke and near(stroke, TEAL) and fill and near(fill, TEAL) and area > 100:
            fill_rects.append(rect)
        if (stroke and near(stroke, TEAL)
                and (fill is None or not near(fill, TEAL))
                and area > 3000):
            outer_rects.append(rect)

    chapters = []
    for fill_r in fill_rects:
        # Match outer border rect (same y-origin, fill_r x inside outer x)
        outer = next(
            (o for o in outer_rects
             if o.x0 <= fill_r.x0 + 5 and o.x1 >= fill_r.x1 - 5
             and abs(o.y0 - fill_r.y0) < 5),
            None,
        )

        # "BÖLÜM N" white ArialMT span inside the fill bar
        bolum_span = next(
            (s for s in all_spans
             if near(s["rgb"], WHITE) and "Arial" in s["font"]
             and fill_r.x0 <= s["x0"] <= fill_r.x1
             and fill_r.y0 <= s["y0"] <= fill_r.y1),
            None,
        )
        if not bolum_span:
            continue

        bolum_no = int(re.search(r"\d+", bolum_span["text"]).group())
        col_x0   = fill_r.x0 - 5
        col_x1   = outer.x1 if outer else fill_r.x0 + 220
        card_y0  = fill_r.y0
        card_y1  = fill_r.y1

        # Chapter title: brand-red size-11 spans inside card x-range, right of fill bar
        title_spans = [
            s for s in all_spans
            if near(s["rgb"], BRAND_RED) and abs(s["size"] - 11) < 1
            and s["x0"] > fill_r.x1 - 5
            and col_x0 <= s["x0"] <= col_x1 + 5
            and card_y0 - 5 <= s["y0"] <= card_y1 + 5
        ]
        title_spans.sort(key=lambda s: s["y0"])
        title = " ".join(s["text"] for s in title_spans)

        # Entry spans: size-10 Skia-Regular below card, in same column x-range
        entry_spans = [
            s for s in all_spans
            if abs(s["size"] - 10) < 0.5 and "Skia" in s["font"]
            and s["y0"] > card_y1
            and col_x0 <= s["x0"] <= col_x1 + 5
        ]

        entries = parse_entries(entry_spans)

        chapters.append({
            "bolum_no":       bolum_no,
            "title":          title,
            "card_page_index": page_index,
            "entries":        entries,
        })

    return chapters


# ── main ──────────────────────────────────────────────────────────────────────

def main(pdf_path: str, output_path: Path, png_base: Path):
    doc = fitz.open(pdf_path)

    icindekiler_page, toc_page_indices = find_toc_pages(doc)
    print(f"İçindekiler page index : {icindekiler_page}")
    print(f"TOC page indices       : {toc_page_indices}")

    all_chapters = []
    for pi in toc_page_indices:
        chs = parse_toc_page(doc[pi], pi)
        all_chapters.extend(chs)

    all_chapters.sort(key=lambda c: c["bolum_no"])
    print(f"Chapters parsed        : {len(all_chapters)}")

    for ch in all_chapters:
        total = sum(1 + len(e.get("children", [])) for e in ch["entries"])
        print(f"\n  BÖLÜM {ch['bolum_no']}: {ch['title']}  "
              f"(page idx {ch['card_page_index']}, {total} entries)")
        for e in ch["entries"]:
            print(f"    {e['text']}  →  p.{e['page']}")
            for c in e.get("children", []):
                print(f"        {c['text']}  →  p.{c['page']}")

    # ── build output JSON ─────────────────────────────────────────────────────
    output = {
        "source": {
            "pdf": pdf_path,
        },
        "template": {
            "name":        "icindekiler",
            "description": "Table of Contents (İçindekiler) with BÖLÜM chapter cards and TOC entries",
            "color_signatures": {
                "heading_brand_red":  {"rgb": list(BRAND_RED), "hex": rgb_hex(BRAND_RED)},
                "card_teal":          {"rgb": list(TEAL),      "hex": rgb_hex(TEAL)},
                "bolum_text_white":   {"rgb": list(WHITE),     "hex": rgb_hex(WHITE)},
            },
            "detection_rules": [
                "Find brand-red Swiss721BT-Roman span with text 'İçindekiler' → heading page",
                "Find all pages with white ArialMT 'BÖLÜM N' text in teal-filled rect",
                "Each page has two chapter cards (left / right column, split at page midpoint)",
                "Card fill bar (teal stroke+fill): contains 'BÖLÜM N' white text",
                "Chapter title: brand-red Skia-Regular size-11 spans right of fill bar, inside card y-range",
                "Entries: Skia-Regular size-10 below card in same column x-range",
                "Entry level: brand-red → section, dark rgb(34,31,31) → subsection",
                "Page number: extracted via tab pattern '\\t N', dot-run '…N', or standalone number span",
            ],
        },
        "toc": {
            "heading":              "İçindekiler",
            "heading_page_index":   icindekiler_page,
            "toc_page_indices":     toc_page_indices,
            "chapters":             all_chapters,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nSaved → {output_path}")

    # ── render one PNG per TOC page ───────────────────────────────────────────
    for pi in toc_page_indices:
        page = doc[pi]
        mat  = fitz.Matrix(PNG_DPI, PNG_DPI)
        pix  = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        out  = png_base.parent / f"{png_base.name}_p{pi}.png"
        pix.save(str(out))
        print(f"  PNG  → {out}  ({pix.width}x{pix.height} px)")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect book TOC (İçindekiler)")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON path")
    ap.add_argument("--png-base", default=str(DEFAULT_PNG), help="PNG base path")
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_base))
