#!/usr/bin/env python3
"""
ch_answer.py — Detect and parse answer-key pages via PyMuPDF.

Two answer-key page types are handled (may co-occur on a single page):

  TYPE A — "neler öğrendik yanıt anahtarı"
    Detection: span.text.lower() == 'neler öğrendik yanıt anahtarı'
    Content  : list of {number, answer, reference_text}
                 number         — white Skia size≈12  "N."
                 answer         — white Skia size≈11  "A"/"B"/"C"/"D"/"E"
                 reference_text — dark  AGaramondPro size≈10

  TYPE B — "Araştır Yanıt Anahtarı"
    Detection: two consecutive brand-red spans "Araştır Yanıt" + "Anahtarı"
    Content  : list of {number, answer_text}
                 number      — white Skia size≈12  "Araştır N"
                 answer_text — dark  AGaramondPro size≈10 paragraphs

Saves result to layer1/ch_answer.json and per-page PNGs layer1/ch_answer_p{idx}.png
"""

import json
import fitz
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "layer1" / "ch_answer.json"
DEFAULT_PNG    = Path(__file__).parent / "layer1" / "ch_answer"
PNG_DPI        = 3.0

BRAND_RED  = (165,  45,  59)
WHITE      = (255, 255, 255)
DARK       = ( 34,  31,  31)
COLOUR_TOL = 25

NELER_HEADING   = "neler öğrendik yanıt anahtarı"
ARASTIR_HEADING = "araştır yanıt"   # first part; second part is "anahtarı"


def color_int_to_rgb(v: int):
    return (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF


def near(rgb, ref, tol=COLOUR_TOL):
    return all(abs(rgb[i] - ref[i]) <= tol for i in range(3))


def rgb_hex(rgb):
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def bbox_dict(b):
    return {"x1": round(b[0], 2), "y1": round(b[1], 2),
            "x2": round(b[2], 2), "y2": round(b[3], 2)}


# ── page detection ─────────────────────────────────────────────────────────────

def detect_page(page) -> tuple[bool, bool]:
    """Return (has_neler, has_arastir) for this page."""
    texts = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                texts.append(span["text"].strip().lower())
    full = " ".join(texts)
    has_neler   = NELER_HEADING in full
    has_arastir = ARASTIR_HEADING in full and "anahtarı" in full
    return has_neler, has_arastir


# ── span collector ─────────────────────────────────────────────────────────────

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
                    "rgb":  [r, g, b],
                    "font": span["font"],
                    "size": round(span["size"], 1),
                    "bbox": bbox_dict(span["bbox"]),
                })
    return spans


# ── Type A parser — neler öğrendik ────────────────────────────────────────────

def parse_neler_answers(all_spans: list[dict], neler_y: float) -> list[dict]:
    """
    Extract {number, answer, reference_text} entries from a neler-answer section.
    neler_y is the y1 of the heading span (entries start below it).
    """
    # Question-number spans: white Skia size≈12, text like "1." or "10."
    num_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), WHITE) and "Skia" in s["font"]
        and 11 <= s["size"] <= 13
        and s["bbox"]["y1"] < neler_y  # they appear ABOVE the heading (layout quirk)
        or (
            near(tuple(s["rgb"]), WHITE) and "Skia" in s["font"]
            and 11 <= s["size"] <= 13
            and s["bbox"]["y1"] >= neler_y - 100
        )
    ]
    # Simplify: all white Skia size 11-13 spans that look like "N." or "N"
    num_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), WHITE) and "Skia" in s["font"]
        and 11 <= s["size"] <= 13
        and (s["text"].rstrip(".").isdigit())
    ]

    # Answer-letter spans: white Skia size≈11, single uppercase letter
    letter_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), WHITE) and "Skia" in s["font"]
        and 10 <= s["size"] <= 12
        and len(s["text"]) == 1 and s["text"] in "ABCDE"
    ]

    # Reference text spans: dark AGaramondPro size≈10
    ref_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), DARK) and "AGaramondPro" in s["font"]
        and 9 <= s["size"] <= 11
    ]
    ref_spans.sort(key=lambda s: (round(s["bbox"]["x1"] / 250), s["bbox"]["y1"]))

    # For each number span, find the letter at same (x,y), then the ref lines below it
    answers = []
    for ns in num_spans:
        ny, nx = ns["bbox"]["y1"], ns["bbox"]["x1"]
        qno = int(ns["text"].rstrip("."))

        # closest letter span: same column (x within 60pt), close y (within 15pt)
        letter = next(
            (l["text"] for l in letter_spans
             if abs(l["bbox"]["x1"] - nx) < 60 and abs(l["bbox"]["y1"] - ny) < 15),
            None,
        )

        # reference lines: same column (x within 100pt), y within ~70pt below number
        ref_lines = [
            s["text"].replace("\xad", "")
            for s in ref_spans
            if abs(s["bbox"]["x1"] - nx) < 100
            and ny - 5 <= s["bbox"]["y1"] <= ny + 70
        ]
        reference_text = " ".join(ref_lines)

        answers.append({
            "number":         qno,
            "answer":         letter,
            "reference_text": reference_text,
        })

    answers.sort(key=lambda a: a["number"])
    return answers


# ── Type B parser — araştır yanıt anahtarı ────────────────────────────────────

def parse_arastir_answers(all_spans: list[dict], arastir_y: float) -> list[dict]:
    """
    Extract {number, answer_text} entries from an araştır-answer section.
    arastir_y is the y1 of the "Araştır Yanıt" heading span.
    """
    # Section-label spans: white Skia size≈12, text like "Araştır N"
    label_spans = sorted(
        [s for s in all_spans
         if near(tuple(s["rgb"]), WHITE) and "Skia" in s["font"]
         and 11 <= s["size"] <= 13
         and s["text"].startswith("Araştır ")
         and s["bbox"]["y1"] > arastir_y],
        key=lambda s: s["bbox"]["y1"],
    )

    # Body spans: dark AGaramondPro size≈10, below heading
    body_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), DARK) and "AGaramondPro" in s["font"]
        and 9 <= s["size"] <= 11
        and s["bbox"]["y1"] > arastir_y
    ]
    body_spans.sort(key=lambda s: s["bbox"]["y1"])

    answers = []
    for i, ls in enumerate(label_spans):
        ly0 = ls["bbox"]["y1"]
        ly1 = label_spans[i + 1]["bbox"]["y1"] if i + 1 < len(label_spans) else 9999

        section_body = [
            s["text"].replace("\xad", "")
            for s in body_spans
            if ly0 <= s["bbox"]["y1"] < ly1
        ]
        answers.append({
            "number":      ls["text"],   # e.g. "Araştır 1"
            "answer_text": " ".join(section_body),
        })

    return answers


# ── full page parser ───────────────────────────────────────────────────────────

def parse_ch_answer(page) -> dict:
    all_spans = collect_spans(page)

    # chapter number: white ArialMT size≈22
    chapter_no_span = next(
        (s for s in all_spans
         if near(tuple(s["rgb"]), WHITE) and "Arial" in s["font"]
         and s["size"] > 18 and s["text"].isdigit()),
        None,
    )
    chapter_no = int(chapter_no_span["text"]) if chapter_no_span else None

    # ── Type A ────────────────────────────────────────────────────────────────
    neler_span = next(
        (s for s in all_spans if s["text"].lower() == NELER_HEADING), None
    )
    neler_answers = None
    if neler_span:
        neler_answers = parse_neler_answers(all_spans, neler_span["bbox"]["y1"])

    # ── Type B ────────────────────────────────────────────────────────────────
    # Heading is split: "Araştır Yanıt" then "Anahtarı" (consecutive brand-red spans)
    arastir_span = next(
        (s for s in all_spans
         if s["text"].lower() == "araştır yanıt"
         and near(tuple(s["rgb"]), BRAND_RED)),
        None,
    )
    arastir_answers = None
    if arastir_span:
        arastir_answers = parse_arastir_answers(all_spans, arastir_span["bbox"]["y1"])

    # Determine page type tag
    if neler_span and arastir_span:
        answer_type = "both"
    elif neler_span:
        answer_type = "neler_only"
    else:
        answer_type = "arastir_only"

    return {
        "chapter_no":      chapter_no,
        "answer_type":     answer_type,
        "neler_heading":   neler_span,
        "neler_answers":   neler_answers,
        "arastir_heading": arastir_span,
        "arastir_answers": arastir_answers,
    }


# ── main ───────────────────────────────────────────────────────────────────────

def main(pdf_path: str, output_path: Path, png_base: Path):
    doc = fitz.open(pdf_path)
    all_results = []

    for pi in range(len(doc)):
        page = doc[pi]
        has_neler, has_arastir = detect_page(page)
        if not (has_neler or has_arastir):
            continue

        pw = round(page.rect.width,  2)
        ph = round(page.rect.height, 2)
        print(f"\nPage {pi + 1} (idx {pi})  {pw}×{ph} pt")

        data = parse_ch_answer(page)
        print(f"  Chapter     : {data['chapter_no']}")
        print(f"  Type        : {data['answer_type']}")

        if data["neler_answers"] is not None:
            print(f"  Neler ans.  : {len(data['neler_answers'])} entries")
            for a in data["neler_answers"][:3]:
                print(f"    {a['number']}. → {a['answer']}  |  {a['reference_text'][:50]}")

        if data["arastir_answers"] is not None:
            print(f"  Araştır ans.: {len(data['arastir_answers'])} entries")
            for a in data["arastir_answers"][:2]:
                print(f"    {a['number']} → {a['answer_text'][:60]}")

        result = {"page_index": pi, "page_number": pi + 1, **data}
        all_results.append(result)

        mat = fitz.Matrix(PNG_DPI, PNG_DPI)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        out = png_base.parent / f"{png_base.name}_p{pi}.png"
        pix.save(str(out))
        print(f"  PNG  → {out.name}  ({pix.width}×{pix.height} px)")

    output = {
        "source": {"pdf": pdf_path},
        "template": {
            "name":        "ch_answer",
            "description": "Chapter answer-key pages: 'neler öğrendik yanıt anahtarı' (MCQ) and/or 'Araştır Yanıt Anahtarı' (open-ended)",
            "detection_rules": [
                "span.text.lower() == 'neler öğrendik yanıt anahtarı'  (Type A)",
                "span.text.lower() == 'araştır yanıt' followed by 'anahtarı' (Type B)",
                "Page is included if either or both rules match",
            ],
            "color_signatures": {
                "brand_red": {"rgb": list(BRAND_RED), "hex": rgb_hex(BRAND_RED)},
            },
        },
        "total_pages":     len(all_results),
        "ch_answer_pages": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nTotal pages  : {len(all_results)}")
    print(f"Saved        → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect chapter answer key pages")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON path")
    ap.add_argument("--png-base", default=str(DEFAULT_PNG), help="PNG base path")
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_base))
