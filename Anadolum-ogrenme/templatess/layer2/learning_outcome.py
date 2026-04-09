#!/usr/bin/env python3
"""
learning_outcome.py — Detect "Öğrenme Çıktısı" learning-outcome blocks via PyMuPDF.

Template signature:
  - "Öğrenme Çıktısı" label : rgb(240, 88, 117)  #F05875  Swiss721BT-Bold  (above the bar)
  - Pink divider bar        : fill #F05875, width > 400 pt  (main anchor)
  - Learning outcome text   : white Skia-Regular inside the bar
  - Three action cards      : Araştır / İlişkilendir / Anlat/Paylaş  (below the bar)

Crop rules:
  top    = min y of (label text, icon drawings above bar) − 5
  bottom = max y of colored drawings below bar (excluding footer zone) + 5
  left   = min x of (bar, icon) − 5
  right  = bar x2 + 5

Saves result to layer2/learning_outcome.json
Saves PNG crops   to layer2/learning_outcome_p{page_index}.png
"""

import json
import fitz
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).parent / "layer2" / "learning_outcome.json"
DEFAULT_PNG    = Path(__file__).parent / "layer2"
PNG_DPI        = 3.0

# ── colour constants ──────────────────────────────────────────────────────────
PINK        = (240, 88,  117)  # #F05875 — label + bar fill
CARD_COLORS = [                 # three action card fill colours
    (249, 163,  78),            # #F9A34E  Araştır   (orange)
    (133, 197,  85),            # #85C555  İlişkilendir (green)
    ( 31, 167, 224),            # #1FA7E0  Anlat/Paylaş (blue)
]
CARD_TYPE_MAP = {               # map card colour index → semantic type
    0: "arastir",
    1: "iliskilendir",
    2: "anlat_paylas",
}
COLOUR_TOL = 20

# Minimum bar width to distinguish the full-width bar from small pink accents
BAR_MIN_WIDTH = 400   # pt

# Footer exclusion: ignore drawings whose y2 is this close to the page bottom
FOOTER_MARGIN = 40    # pt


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


def is_bw(rgb):
    return all(c < 30 for c in rgb) or all(c > 225 for c in rgb)


# ── per-page detection ────────────────────────────────────────────────────────

def find_learning_outcomes(page) -> list[dict]:
    """
    Detect all learning-outcome blocks on the page.
    Returns a list of block dicts (one per pink bar found).
    """
    page_h    = page.rect.height
    drawings  = page.get_drawings()

    # ── find pink bars ────────────────────────────────────────────────────────
    bars = []
    for path in drawings:
        fill = f2rgb(path.get("fill"))
        rect = path.get("rect")
        if rect and fill and near(fill, PINK) and (rect.x1 - rect.x0) >= BAR_MIN_WIDTH:
            bars.append(rect)

    if not bars:
        return []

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
                    "text":  t,
                    "rgb":   [r, g, b],
                    "hex":   rgb_hex((r, g, b)),
                    "font":  span["font"],
                    "size":  round(span["size"], 1),
                    "bbox":  bbox_dict(span["bbox"]),
                })

    blocks = []
    for bar in bars:
        # ── label ("Öğrenme Çıktısı"): pink text just above the bar ─────────
        label_spans = [
            s for s in all_spans
            if near(tuple(s["rgb"]), PINK)
            and bar.y0 - 40 <= s["bbox"]["y1"] <= bar.y0 + 5
        ]
        label_text = " ".join(s["text"] for s in label_spans) if label_spans else None

        # ── learning outcome text (white, inside bar) ─────────────────────────
        outcome_spans = [
            s for s in all_spans
            if s["rgb"] == [255, 255, 255]
            and bar.y0 <= s["bbox"]["y1"] <= bar.y1 + 5
        ]
        outcome_text = " ".join(s["text"] for s in outcome_spans)

        # ── crop: top ─────────────────────────────────────────────────────────
        # Candidates: label y, pink-fill drawings above bar (icon etc.)
        top_candidates = [bar.y0]

        for s in label_spans:
            top_candidates.append(s["bbox"]["y1"])

        for path in drawings:
            rect = path.get("rect")
            fill = f2rgb(path.get("fill"))
            if rect is None:
                continue
            # Drawings that sit just above the bar (icon region)
            if rect.y1 >= bar.y0 - 2 and rect.y0 < bar.y0 and rect.y0 >= bar.y0 - 60:
                top_candidates.append(rect.y0)

        top = min(top_candidates) - 5

        # ── crop: bottom ──────────────────────────────────────────────────────
        # Max y of the three action-card fill rects (orange / green / blue)
        # Using only card colors avoids picking up unrelated page elements
        # (definition boxes, dikkat boxes, figures, etc.)
        bottom_ys = []
        for path in drawings:
            rect = path.get("rect")
            fill = f2rgb(path.get("fill"))
            if rect is None or fill is None:
                continue
            if rect.y0 < bar.y1 - 5:
                continue
            if rect.y1 >= page_h - FOOTER_MARGIN:
                continue
            if any(near(fill, cc) for cc in CARD_COLORS):
                bottom_ys.append(rect.y1)

        bottom = (max(bottom_ys) if bottom_ys else bar.y1) + 5

        # ── action card text extraction ──────────────────────────────────
        # Group card-coloured rects by which CARD_COLOR they match,
        # then collect text spans whose centre falls inside each card area.
        card_rects_by_type = {}   # card_type_index -> union fitz.Rect
        for path in drawings:
            rect = path.get("rect")
            fill = f2rgb(path.get("fill"))
            if rect is None or fill is None:
                continue
            if rect.y0 < bar.y1 - 5:
                continue
            if rect.y1 >= page_h - FOOTER_MARGIN:
                continue
            for ci, cc in enumerate(CARD_COLORS):
                if near(fill, cc):
                    if ci in card_rects_by_type:
                        card_rects_by_type[ci] = card_rects_by_type[ci] | rect
                    else:
                        card_rects_by_type[ci] = +rect  # copy
                    break

        action_cards = []
        for ci in sorted(card_rects_by_type.keys()):
            cr = card_rects_by_type[ci]
            card_spans = [
                s for s in all_spans
                if cr.x0 <= (s["bbox"]["x1"] + s["bbox"]["x2"]) / 2 <= cr.x1  # noqa: W503 (x-centre inside card)
                and cr.y0 <= (s["bbox"]["y1"] + s["bbox"]["y2"]) / 2 <= cr.y1  # noqa: W503 (y-centre inside card)
            ]
            card_text = " ".join(s["text"] for s in card_spans).strip()
            action_cards.append({
                "type":  CARD_TYPE_MAP.get(ci, f"unknown_{ci}"),
                "text":  card_text,
                "bbox":  bbox_dict((cr.x0, cr.y0, cr.x1, cr.y1)),
            })

        # ── crop: left / right ────────────────────────────────────────────────
        x_candidates = [bar.x0, bar.x1]
        for path in drawings:
            rect = path.get("rect")
            fill = f2rgb(path.get("fill"))
            if rect is None or fill is None:
                continue
            if rect.y1 < top or rect.y0 > bottom:
                continue
            if rect.y1 >= page_h - FOOTER_MARGIN:
                continue
            if is_bw(fill):
                continue
            x_candidates.extend([rect.x0, rect.x1])

        left  = min(x_candidates) - 5
        right = max(x_candidates) + 5

        crop = {
            "x1": round(left,    2),
            "y1": round(top,     2),
            "x2": round(right,   2),
            "y2": round(bottom,  2),
        }

        blocks.append({
            "bar_rect":       {"x1": round(bar.x0,2), "y1": round(bar.y0,2),
                               "x2": round(bar.x1,2), "y2": round(bar.y1,2)},
            "label_text":     label_text,
            "outcome_text":   outcome_text,
            "label_spans":    label_spans,
            "outcome_spans":  outcome_spans,
            "action_cards":   action_cards,
            "crop":           crop,
        })

        print(f"    bar  : ({bar.x0:.1f},{bar.y0:.1f}) → ({bar.x1:.1f},{bar.y1:.1f})")
        print(f"    label: {label_text}")
        print(f"    text : {outcome_text[:80]}")
        print(f"    cards: {len(action_cards)} — " + ", ".join(
            f"{c['type']}({len(c['text'])} chars)" for c in action_cards))
        print(f"    crop : {crop}")

    return blocks


# ── main ──────────────────────────────────────────────────────────────────────

def main(pdf_path, output_path, png_dir):
    doc = fitz.open(pdf_path)

    all_results = []

    for pi in range(len(doc)):
        page   = doc[pi]
        blocks = find_learning_outcomes(page)
        if not blocks:
            continue

        pw = round(page.rect.width,  2)
        ph = round(page.rect.height, 2)
        print(f"\nPage {pi + 1} (idx {pi})  {pw}×{ph} pt — {len(blocks)} block(s)")

        for i, blk in enumerate(blocks):
            result = {
                "page_index":  pi,
                "page_number": pi + 1,
                **blk,
            }
            all_results.append(result)

            cr   = blk["crop"]
            clip = fitz.Rect(cr["x1"], cr["y1"], cr["x2"], cr["y2"])
            mat  = fitz.Matrix(PNG_DPI, PNG_DPI)
            pix  = page.get_pixmap(matrix=mat, clip=clip, colorspace=fitz.csRGB)
            suffix = f"_p{pi}" if i == 0 else f"_p{pi}_{i}"
            out  = png_dir / f"learning_outcome{suffix}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            pix.save(str(out))
            print(f"    PNG  → {out.name}  ({pix.width}×{pix.height} px)")

    output = {
        "source": {"pdf": str(pdf_path)},
        "template": {
            "name":        "learning_outcome",
            "description": "Öğrenme Çıktısı block with pink bar, outcome text and three action cards",
            "color_signatures": {
                "pink_bar_and_label": {"rgb": list(PINK), "hex": rgb_hex(PINK)},
            },
            "detection_rules": [
                "Find fill #F05875 rect wider than 400 pt — the pink divider bar",
                "Label 'Öğrenme Çıktısı': same pink colour, Swiss721BT-Bold, up to 40 pt above bar",
                "Outcome text: white Skia-Regular spans inside bar y-range",
                "top    = min y of (label spans, icon drawings above bar) − 5",
                "bottom = max y of three action-card fills (#F9A34E orange / #85C555 green / #1FA7E0 blue) below bar + 5",
                "left   = min x of all template drawings − 5",
                "right  = max x of all template drawings + 5",
            ],
        },
        "total_blocks": len(all_results),
        "learning_outcomes": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nTotal blocks : {len(all_results)}")
    print(f"Saved        → {output_path}")

    doc.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Detect learning outcome blocks")
    ap.add_argument("pdf", help="Path to PDF file")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--png-dir", default=str(DEFAULT_PNG))
    args = ap.parse_args()
    main(args.pdf, Path(args.output), Path(args.png_dir))
