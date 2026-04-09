#!/usr/bin/env python3
"""
ch_quiz.py — Detect and parse "neler öğrendik?" quiz pages via PyMuPDF.

Detection rule (single text match — fully deterministic):
  span.text.lower() == 'neler öğrendik?'

Content extracted per page:
  - chapter_no : white ArialMT size≈22 corner badge
  - heading_span
  - questions  : list of {number, question_text, options{A..E}}
      number        — white Skia-Regular size≈10 circle label
      question_text — dark AGaramondPro size≈10.5 body (before first option)
      options       — dict A-E from "X.\\t ..." answer-choice lines

Saves result to layer1/ch_quiz.json and per-page PNGs layer1/ch_quiz_p{idx}.png
"""

import json
import re
import fitz
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "layer1" / "ch_quiz.json"
DEFAULT_PNG    = Path(__file__).parent / "layer1" / "ch_quiz"
PNG_DPI        = 3.0

BRAND_RED  = (165,  45,  59)
WHITE      = (255, 255, 255)
DARK       = ( 34,  31,  31)
COLOUR_TOL = 25

HEADING_TEXT = "neler öğrendik?"
OPTION_RE    = re.compile(r"^([A-E])\.\s*\t?\s*(.+)$")


def color_int_to_rgb(v: int):
    return (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF


def near(rgb, ref, tol=COLOUR_TOL):
    return all(abs(rgb[i] - ref[i]) <= tol for i in range(3))


def rgb_hex(rgb):
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def bbox_dict(b):
    return {"x1": round(b[0], 2), "y1": round(b[1], 2),
            "x2": round(b[2], 2), "y2": round(b[3], 2)}


def is_ch_quiz(page) -> bool:
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                if span["text"].strip().lower() == HEADING_TEXT:
                    return True
    return False


def parse_ch_quiz(page) -> dict:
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

    # ── chapter number ────────────────────────────────────────────────────────
    chapter_no_span = next(
        (s for s in all_spans
         if near(tuple(s["rgb"]), WHITE) and "Arial" in s["font"]
         and s["size"] > 18 and s["text"].isdigit()),
        None,
    )
    chapter_no = int(chapter_no_span["text"]) if chapter_no_span else None

    # ── heading span ──────────────────────────────────────────────────────────
    heading_span = next(
        (s for s in all_spans if s["text"].lower() == HEADING_TEXT), None
    )

    # ── question number circles: white Skia-Regular size≈10, integer text ────
    q_number_spans = sorted(
        [s for s in all_spans
         if near(tuple(s["rgb"]), WHITE) and "Skia" in s["font"]
         and s["size"] < 12 and s["text"].isdigit()],
        key=lambda s: (round(s["bbox"]["x1"] / 250), s["bbox"]["y1"]),
    )

    # ── question body spans: dark AGaramondPro size≈10.5 ─────────────────────
    body_spans = [
        s for s in all_spans
        if near(tuple(s["rgb"]), DARK) and "AGaramondPro" in s["font"]
        and 9.5 <= s["size"] <= 11.5
    ]
    body_spans.sort(key=lambda s: (round(s["bbox"]["x1"] / 250), s["bbox"]["y1"]))

    # ── group body spans into questions ──────────────────────────────────────
    # For each question number, collect body spans whose y-range falls between
    # this number circle's y and the next number circle's y (same column).
    questions = []
    for i, qn in enumerate(q_number_spans):
        qno  = int(qn["text"])
        qx   = qn["bbox"]["x1"]
        qy0  = qn["bbox"]["y1"] - 5
        # next number in same column (x within 250pt)
        next_qns = [
            n for j, n in enumerate(q_number_spans)
            if j > i and abs(n["bbox"]["x1"] - qx) < 250
        ]
        qy1 = next_qns[0]["bbox"]["y1"] - 5 if next_qns else 9999

        q_spans = [
            s for s in body_spans
            if abs(s["bbox"]["x1"] - qx) < 250
            and qy0 <= s["bbox"]["y1"] <= qy1
        ]

        # Split into question text vs options
        q_text_parts, options = [], {}
        for s in q_spans:
            m = OPTION_RE.match(s["text"])
            if m:
                options[m.group(1)] = m.group(2).strip()
            else:
                q_text_parts.append(s["text"].replace("\xad", ""))

        questions.append({
            "number":        qno,
            "question_text": " ".join(q_text_parts),
            "options":       options,
        })

    questions.sort(key=lambda q: q["number"])

    return {
        "chapter_no":   chapter_no,
        "heading_span": heading_span,
        "questions":    questions,
    }


def main(pdf_path: str, output_path: Path, png_base: Path):
    doc = fitz.open(pdf_path)
    all_results = []

    for pi in range(len(doc)):
        page = doc[pi]
        if not is_ch_quiz(page):
            continue

        pw = round(page.rect.width,  2)
        ph = round(page.rect.height, 2)
        print(f"\nPage {pi + 1} (idx {pi})  {pw}×{ph} pt")

        data = parse_ch_quiz(page)
        print(f"  Chapter   : {data['chapter_no']}")
        print(f"  Questions : {len(data['questions'])}")
        for q in data["questions"]:
            print(f"    Q{q['number']}: {q['question_text'][:60]}  options={list(q['options'].keys())}")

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
            "name":        "ch_quiz",
            "description": "Chapter self-test quiz page with multiple-choice questions",
            "detection_rules": [
                "span.text.lower() == 'neler öğrendik?'",
            ],
            "color_signatures": {
                "brand_red": {"rgb": list(BRAND_RED), "hex": rgb_hex(BRAND_RED)},
            },
        },
        "total_pages": len(all_results),
        "ch_quiz_pages": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nTotal pages  : {len(all_results)}")
    print(f"Saved        → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect chapter quiz pages")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON path")
    ap.add_argument("--png-base", default=str(DEFAULT_PNG), help="PNG base path")
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_base))
