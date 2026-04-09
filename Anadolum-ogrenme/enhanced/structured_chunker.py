#!/usr/bin/env python3
"""
structured_chunker.py -- Produce 16 highly-structured RAG chunk types
from Layer 1 + Layer 2 JSON outputs + layout_json data.

Chunk types produced:
  1. book_index         -- Kitap icindekiler
  2. chapter_card       -- Bolum acilis karti (baslik, ogrenme ciktilari, anahtar sozcukler)
  3. section_summary    -- Ozet sayfasindan alt-baslik bazinda ozet
  4. quiz_mcq           -- Coktan secmeli sorular (tek tek)
  5. quiz_answer_key    -- Coktan secmeli yanit anahtari
  6. activity_research  -- Arastir sorulari
  7. activity_research_answer -- Arastir yanit anahtari
  8. learning_outcome   -- Ogrenme ciktisi bloklari
  9. section_content    -- Ana konu icerigi (layout_json'dan)
 10. attention_box      -- Dikkat kutusu
 11. definition_box     -- Tanim kutusu
 12. internet_box       -- Internet kaynagi kutusu
 13. table_block        -- Tablo bloklari
 14. figure_block       -- Sekil bloklari
 15. relate_life        -- Yasamla Iliskilendir bloklari
 16. references         -- Bolum sonu kaynakca

Usage:
    python structured_chunker.py <pdf_output_dir> [--layer-dir <dir>]
"""

import argparse
import json
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# Map legacy layout local_template chunk_type -> structured schema (Chroma / rag_query)
LAYOUT_TEMPLATE_TO_STRUCTURED = {
    "local_template_table": "table_block",
    "local_template_figure": "figure_block",
    "local_template_warning_box": "attention_box",
    "local_template_definition_box": "definition_box",
    "local_template_internet_info_box": "internet_box",
    "local_template_learning_outcomes_block": "learning_outcome",
}


# ---------------------------------------------------------------------------
# JSON Loaders
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        log.warning("Missing: %s", path)
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_layer1(layer_dir: Path) -> dict:
    l1 = layer_dir / "layer1_json"
    return {
        "index": _load_json(l1 / "index.json"),
        "ch_index": _load_json(l1 / "ch_index.json"),
        "ch_sum": _load_json(l1 / "ch_sum.json"),
        "ch_quiz": _load_json(l1 / "ch_quiz.json"),
        "ch_answer": _load_json(l1 / "ch_answer.json"),
    }


def load_layer2(layer_dir: Path) -> dict:
    l2 = layer_dir / "layer2_json"
    return {
        "attention": _load_json(l2 / "attention.json"),
        "definition": _load_json(l2 / "definition.json"),
        "figure": _load_json(l2 / "figure.json"),
        "internet": _load_json(l2 / "internet.json"),
        "learning_outcome": _load_json(l2 / "learning_outcome.json"),
        "relate_life": _load_json(l2 / "relate_life.json"),
        "table": _load_json(l2 / "table.json"),
    }


def load_layout_pages(pdf_output_dir: Path) -> list[dict]:
    json_dir = pdf_output_dir / "layout_json"
    if not json_dir.exists():
        return []
    pages = []
    for jf in sorted(json_dir.glob("*.json")):
        with open(jf, "r", encoding="utf-8") as f:
            pages.append(json.load(f))
    pages.sort(key=lambda p: p["page_number"])
    return pages


def load_chapters(pdf_output_dir: Path) -> list[dict]:
    summary = _load_json(pdf_output_dir / "summary.json")
    if summary:
        return summary.get("chapters", [])
    return []


# ---------------------------------------------------------------------------
# Chapter/Section Helpers
# ---------------------------------------------------------------------------
def build_chapter_map(chapters: list[dict]) -> dict:
    """Map page_number -> chapter dict."""
    sorted_chs = sorted(chapters, key=lambda c: c["page_start"])
    ch_map = {}
    for i, ch in enumerate(sorted_chs):
        end = sorted_chs[i + 1]["page_start"] if i + 1 < len(sorted_chs) else 9999
        for pg in range(ch["page_start"], end):
            ch_map[pg] = ch
    return ch_map


def get_chapter_info(ch: dict | None) -> dict:
    if not ch:
        return {"bolum_no": 0, "chapter_title": "", "chapter_page_start": 0}
    return {
        "bolum_no": ch.get("chapter_number", 0),
        "chapter_title": ch.get("title", ""),
        "chapter_page_start": ch.get("page_start", 0),
    }


# ---------------------------------------------------------------------------
# 1. Book Index chunks
# ---------------------------------------------------------------------------
def make_book_index_chunks(l1: dict, pdf_stem: str) -> list[dict]:
    index_data = l1.get("index")
    if not index_data:
        return []

    toc = index_data.get("toc", {})
    chapters = toc.get("chapters", [])
    if not chapters:
        return []

    text_parts = ["# Kitap Icindekiler\n"]
    for ch in chapters:
        text_parts.append(f"\n## BOLUM {ch['bolum_no']}: {ch['title']}")
        for entry in ch.get("entries", []):
            pg = entry.get("page", "")
            text_parts.append(f"  - {entry['text']}  (s. {pg})")
            for child in entry.get("children", []):
                cpg = child.get("page", "")
                text_parts.append(f"    - {child['text']}  (s. {cpg})")

    full_text = "\n".join(text_parts).strip()
    return [{
        "chunk_id": f"{pdf_stem}__book_index",
        "text": full_text,
        "metadata": {
            "source_pdf": f"{pdf_stem}.pdf",
            "pdf_stem": pdf_stem,
            "page_start": toc.get("heading_page_index", 0) + 1,
            "page_end": max((toc.get("toc_page_indices", [0]))) + 1,
            "section_title": "Icindekiler",
            "chapter_title": "",
            "chapter_page_start": 0,
            "chunk_type": "book_index",
            "bolum_no": 0,
            "word_count": len(full_text.split()),
        },
    }]


# ---------------------------------------------------------------------------
# 2. Chapter Card chunks
# ---------------------------------------------------------------------------
def make_chapter_card_chunks(l1: dict, pdf_stem: str) -> list[dict]:
    ch_index_data = l1.get("ch_index")
    if not ch_index_data:
        return []

    chunks = []
    for page_data in ch_index_data.get("ch_index_pages", []):
        bolum_no = page_data.get("bolum_no", 0)
        title = page_data.get("title", "")
        keywords = page_data.get("keywords", [])
        sections = page_data.get("section_teasers", [])
        page_idx = page_data.get("page_index", 0)

        parts = [f"BOLUM {bolum_no}: {title}"]

        if sections:
            parts.append("OGRENME CIKTILARI:")
            for sec in sections:
                sec_num = sec.get("number", "")
                sec_title = sec.get("title", "")
                outcomes = sec.get("outcomes", [])
                outcome_text = "; ".join(outcomes) if outcomes else ""
                if outcome_text:
                    parts.append(f"{sec_num}. {sec_title} -- {outcome_text}")
                else:
                    parts.append(f"{sec_num}. {sec_title}")

        if keywords:
            parts.append(f"ANAHTAR SOZCUKLER: {', '.join(keywords)}")

        full_text = "\n".join(parts).strip()
        chunks.append({
            "chunk_id": f"{pdf_stem}__ch{bolum_no:02d}_card",
            "text": full_text,
            "metadata": {
                "source_pdf": f"{pdf_stem}.pdf",
                "pdf_stem": pdf_stem,
                "page_start": page_idx + 1,
                "page_end": page_idx + 1,
                "section_title": f"Bolum {bolum_no} Karti",
                "chapter_title": title,
                "chapter_page_start": page_idx + 1,
                "chunk_type": "chapter_card",
                "bolum_no": bolum_no,
                "section_count": len(sections),
                "keywords": json.dumps(keywords, ensure_ascii=False),
                "word_count": len(full_text.split()),
            },
        })
    return chunks


# ---------------------------------------------------------------------------
# 3. Section Summary chunks (per sub-heading)
# ---------------------------------------------------------------------------
def make_section_summary_chunks(l1: dict, pdf_stem: str) -> list[dict]:
    ch_sum_data = l1.get("ch_sum")
    if not ch_sum_data:
        return []

    chunks = []
    for page_data in ch_sum_data.get("ch_sum_pages", []):
        ch_no = page_data.get("chapter_no", 0)
        page_idx = page_data.get("page_index", 0)
        badge = page_data.get("outcome_badge", {})
        summary_text = page_data.get("summary_text", "")

        section_title = badge.get("section_title", "")
        outcome_number = badge.get("number", "")
        outcome_desc = badge.get("description", "")

        parts = []
        parts.append(f"BASLIK: Bolum {ch_no}")
        if section_title:
            parts.append(f"ALT BASLIK: {section_title}")
        if outcome_number and outcome_desc:
            parts.append(f"OGRENME CIKTISI {outcome_number}: {outcome_desc}")
        if summary_text:
            parts.append(f"OZET: {summary_text}")

        full_text = "\n".join(parts).strip()
        if not full_text:
            continue

        section_id = f"{ch_no}.{outcome_number}" if outcome_number else f"{ch_no}.sum_p{page_idx}"

        chunks.append({
            "chunk_id": f"{pdf_stem}__{section_id}_summary",
            "text": full_text,
            "metadata": {
                "source_pdf": f"{pdf_stem}.pdf",
                "pdf_stem": pdf_stem,
                "page_start": page_idx + 1,
                "page_end": page_idx + 1,
                "section_title": section_title or f"Ozet (Bolum {ch_no})",
                "chapter_title": f"Bolum {ch_no}",
                "chapter_page_start": 0,
                "chunk_type": "section_summary",
                "bolum_no": ch_no,
                "section_id": section_id,
                "learning_outcome_id": outcome_number,
                "learning_outcome_text": outcome_desc,
                "chunk_source": "kitap_ozeti",
                "word_count": len(full_text.split()),
            },
        })
    return chunks


# ---------------------------------------------------------------------------
# 4. Quiz MCQ chunks (one per question)
# ---------------------------------------------------------------------------
def build_answer_lookup(l1: dict) -> dict:
    """Build {(bolum_no, question_number): {answer, reference_text}} from ch_answer data."""
    ch_answer_data = l1.get("ch_answer")
    if not ch_answer_data:
        return {}
    lookup = {}
    for page_data in ch_answer_data.get("ch_answer_pages", []):
        ch_no = page_data.get("chapter_no", 0)
        for ans in page_data.get("neler_answers", []):
            num = ans.get("number", "")
            lookup[(ch_no, str(num))] = {
                "answer": ans.get("answer", ""),
                "reference_text": ans.get("reference_text", ""),
            }
    return lookup


def make_quiz_mcq_chunks(l1: dict, pdf_stem: str, answer_lookup: dict | None = None) -> list[dict]:
    ch_quiz_data = l1.get("ch_quiz")
    if not ch_quiz_data:
        return []
    if answer_lookup is None:
        answer_lookup = {}

    chunks = []
    for page_data in ch_quiz_data.get("ch_quiz_pages", []):
        ch_no = page_data.get("chapter_no", 0)
        page_idx = page_data.get("page_index", 0)
        questions = page_data.get("questions", [])

        for q in questions:
            q_num = q.get("number", "")
            q_text = q.get("question_text", "")
            options = q.get("options", {})

            # Lookup correct answer and reference topic
            ans_info = answer_lookup.get((ch_no, str(q_num)), {})
            correct_answer = ans_info.get("answer", "")
            reference_topic = ans_info.get("reference_text", "")

            parts = [f"SORU {q_num}: {q_text}"]
            opt_parts = []
            for label in sorted(options.keys()):
                opt_parts.append(f"{label}. {options[label]}")
            parts.append("SECENEKLER: " + " ".join(opt_parts))
            if correct_answer:
                parts.append(f"DOGRU CEVAP: {correct_answer}")
            if reference_topic:
                parts.append(f"REFERANS KONU: {reference_topic}")

            full_text = "\n".join(parts).strip()

            chunks.append({
                "chunk_id": f"{pdf_stem}__ch{ch_no:02d}_quiz_q{q_num}",
                "text": full_text,
                "metadata": {
                    "source_pdf": f"{pdf_stem}.pdf",
                    "pdf_stem": pdf_stem,
                    "page_start": page_idx + 1,
                    "page_end": page_idx + 1,
                    "section_title": f"Neler Ogrendik? - Soru {q_num}",
                    "chapter_title": f"Bolum {ch_no}",
                    "chapter_page_start": 0,
                    "chunk_type": "quiz_mcq",
                    "bolum_no": ch_no,
                    "question_number": q_num,
                    "question_type": "coktan_secmeli",
                    "correct_answer": correct_answer,
                    "reference_topic": reference_topic,
                    "word_count": len(full_text.split()),
                },
            })
    return chunks


# ---------------------------------------------------------------------------
# 5+6+7. Answer Key chunks
# ---------------------------------------------------------------------------
def make_answer_key_chunks(l1: dict, pdf_stem: str) -> list[dict]:
    ch_answer_data = l1.get("ch_answer")
    if not ch_answer_data:
        return []

    chunks = []
    for page_data in ch_answer_data.get("ch_answer_pages", []):
        ch_no = page_data.get("chapter_no", 0)
        page_idx = page_data.get("page_index", 0)

        neler_answers = page_data.get("neler_answers")
        if neler_answers:
            parts = [f"## Bolum {ch_no} - Neler Ogrendik Yanit Anahtari\n"]
            for ans in neler_answers:
                num = ans.get("number", "")
                answer = ans.get("answer", "")
                ref = ans.get("reference_text", "")
                parts.append(f"{num}. Dogru cevap: {answer}")
                if ref:
                    parts.append(f"   Aciklama: {ref}")

            full_text = "\n".join(parts).strip()
            chunks.append({
                "chunk_id": f"{pdf_stem}__ch{ch_no:02d}_quiz_answer_key",
                "text": full_text,
                "metadata": {
                    "source_pdf": f"{pdf_stem}.pdf",
                    "pdf_stem": pdf_stem,
                    "page_start": page_idx + 1,
                    "page_end": page_idx + 1,
                    "section_title": f"Neler Ogrendik Yanit Anahtari (Bolum {ch_no})",
                    "chapter_title": f"Bolum {ch_no}",
                    "chapter_page_start": 0,
                    "chunk_type": "quiz_answer_key",
                    "bolum_no": ch_no,
                    "word_count": len(full_text.split()),
                },
            })

        arastir_answers = page_data.get("arastir_answers")
        if arastir_answers:
            for ans in arastir_answers:
                num = ans.get("number", "")
                answer_text = ans.get("answer_text", "")

                full_text = f"ARASTIR {num} -- Bolum {ch_no}:\nCEVAP: {answer_text}".strip()
                chunks.append({
                    "chunk_id": f"{pdf_stem}__ch{ch_no:02d}_research_answer_{num}",
                    "text": full_text,
                    "metadata": {
                        "source_pdf": f"{pdf_stem}.pdf",
                        "pdf_stem": pdf_stem,
                        "page_start": page_idx + 1,
                        "page_end": page_idx + 1,
                        "section_title": f"Arastir Yanit Anahtari {num} (Bolum {ch_no})",
                        "chapter_title": f"Bolum {ch_no}",
                        "chapter_page_start": 0,
                        "chunk_type": "activity_research",
                        "bolum_no": ch_no,
                        "activity_number": num,
                        "question_type": "arastirma",
                        "has_answer": True,
                        "word_count": len(full_text.split()),
                    },
                })
    return chunks


# ---------------------------------------------------------------------------
# 8. Learning Outcome chunks
# ---------------------------------------------------------------------------
def make_learning_outcome_chunks(l2: dict, pdf_stem: str, ch_map: dict) -> list[dict]:
    lo_data = l2.get("learning_outcome")
    if not lo_data:
        return []

    chunks = []
    lo_counter = {}  # bolum_no -> counter for learning_outcome_id
    for block in lo_data.get("learning_outcomes", []):
        page_idx = block.get("page_index", 0)
        page_num = page_idx + 1
        outcome_text = block.get("outcome_text", "")

        if not outcome_text:
            continue

        ch = ch_map.get(page_num, {})
        ch_info = get_chapter_info(ch)
        bolum_no = ch_info["bolum_no"]

        lo_counter[bolum_no] = lo_counter.get(bolum_no, 0) + 1
        lo_id = lo_counter[bolum_no]

        # Build text with action card activities
        action_cards = block.get("action_cards", [])
        parts = [f"OGRENME CIKTISI {lo_id}: {outcome_text}"]
        if action_cards:
            parts.append("ETKINLIKLER:")
            for card in action_cards:
                card_type = card.get("type", "")
                card_text = card.get("text", "")
                if card_type == "arastir":
                    parts.append(f"- ARASTIR: {card_text}")
                elif card_type == "iliskilendir":
                    parts.append(f"- ILISKILENDIR: {card_text}")
                elif card_type == "anlat_paylas":
                    parts.append(f"- ANLAT/PAYLAS: {card_text}")

        full_text = "\n".join(parts).strip()

        chunks.append({
            "chunk_id": f"{pdf_stem}__p{page_num:03d}_learning_outcome_{lo_id}",
            "text": full_text,
            "metadata": {
                "source_pdf": f"{pdf_stem}.pdf",
                "pdf_stem": pdf_stem,
                "page_start": page_num,
                "page_end": page_num,
                "section_title": "Ogrenme Ciktisi",
                "chunk_type": "learning_outcome",
                "learning_outcome_id": lo_id,
                "linked_activities": "[]",
                "word_count": len(full_text.split()),
                **ch_info,
            },
        })
    return chunks


# ---------------------------------------------------------------------------
# 9. Section Content chunks (from layout_json)
# ---------------------------------------------------------------------------
SKIP_TYPES = {"Page-header", "Page-footer", "Sidebar"}
SECTION_START_RE = re.compile(r"^(Section-header|Title)$")


def make_section_content_chunks(
    pages: list[dict], chapters: list[dict], pdf_stem: str,
    max_words: int = 800, min_words: int = 80
) -> list[dict]:
    ch_map = build_chapter_map(chapters) if chapters else {}

    all_chunks = []
    current_parts = []
    current_section = ""
    current_pages = set()
    current_page_start = 0
    current_page_end = 0
    current_chapter = None
    sec_counter = 0

    def wc(parts):
        return sum(len(p.split()) for p in parts)

    sub_chunk_counter = {}  # section_id -> counter

    def flush():
        nonlocal current_parts, current_section, current_page_start
        nonlocal current_page_end, sec_counter, current_pages

        if not current_parts:
            return
        text = "\n\n".join(current_parts).strip()
        word_count = len(text.split())
        if word_count == 0:
            current_parts = []
            current_pages = set()
            return

        sec_counter += 1
        ch_info = get_chapter_info(current_chapter)
        section_id = f"{ch_info['bolum_no']}.{sec_counter}"

        sub_chunk_counter[section_id] = sub_chunk_counter.get(section_id, 0) + 1
        sub_idx = sub_chunk_counter[section_id]

        chunk_id = f"{pdf_stem}__{section_id}_content"
        if sub_idx > 1:
            chunk_id = f"{pdf_stem}__{section_id}_content_{sub_idx}"

        pages_list = sorted(current_pages) if current_pages else list(range(current_page_start, current_page_end + 1))

        all_chunks.append({
            "chunk_id": chunk_id,
            "text": text,
            "metadata": {
                "source_pdf": f"{pdf_stem}.pdf",
                "pdf_stem": pdf_stem,
                "page_start": current_page_start,
                "page_end": current_page_end,
                "section_title": current_section,
                "chunk_type": "section_content",
                "section_id": section_id,
                "pages": json.dumps(pages_list),
                "sub_chunk_index": sub_idx,
                "word_count": word_count,
                **ch_info,
            },
        })
        current_parts = []
        current_pages = set()

    for page in pages:
        page_num = page["page_number"]
        blocks = page.get("blocks", [])
        page_ch = ch_map.get(page_num)

        pt = page.get("page_type", "normal_content_page")
        if pt not in ("normal_content_page", ""):
            continue

        if page_ch != current_chapter and current_parts:
            flush()
            current_chapter = page_ch
            current_page_start = page_num
            current_pages = set()
            sec_counter = 0

        current_chapter = page_ch

        for block in blocks:
            btype = block.get("type", "")
            if btype in SKIP_TYPES:
                continue

            text = block.get("text", "").strip()
            if not text:
                continue

            if btype in ("Section-header", "Title"):
                flush()
                current_section = text
                current_page_start = page_num
                current_page_end = page_num
                current_pages = {page_num}
                current_parts.append(f"## {text}")
                continue

            if not current_page_start:
                current_page_start = page_num
            current_page_end = page_num
            current_pages.add(page_num)

            if btype == "Table":
                cells = block.get("cells", [])
                if cells:
                    max_row = max(c["row"] for c in cells)
                    max_col = max(c["col"] for c in cells)
                    grid = [["" for _ in range(max_col + 1)] for _ in range(max_row + 1)]
                    for cell in cells:
                        grid[cell["row"]][cell["col"]] = cell.get("text", "").replace("\n", " ").strip()
                    lines = []
                    for ri, row in enumerate(grid):
                        lines.append("| " + " | ".join(row) + " |")
                        if ri == 0:
                            lines.append("| " + " | ".join("---" for _ in row) + " |")
                    current_parts.append("\n".join(lines))
                else:
                    current_parts.append(text)
            elif btype == "List-item":
                current_parts.append(f"- {text}")
            elif btype in ("Figure", "Picture"):
                caption = block.get("_caption", "")
                current_parts.append(f"[Sekil: {caption}]" if caption else "[Sekil]")
            else:
                current_parts.append(text)

            if wc(current_parts) >= max_words:
                flush()
                current_page_start = page_num
                current_page_end = page_num
                current_pages = {page_num}

    flush()

    if len(all_chunks) > 1:
        merged = [all_chunks[0]]
        for chunk in all_chunks[1:]:
            prev = merged[-1]
            same_ch = prev["metadata"]["bolum_no"] == chunk["metadata"]["bolum_no"]
            if prev["metadata"]["word_count"] < min_words and same_ch:
                prev["text"] += "\n\n" + chunk["text"]
                prev["metadata"]["page_end"] = chunk["metadata"]["page_end"]
                prev["metadata"]["word_count"] = len(prev["text"].split())
                if not prev["metadata"]["section_title"]:
                    prev["metadata"]["section_title"] = chunk["metadata"]["section_title"]
            else:
                merged.append(chunk)
        all_chunks = merged

    return all_chunks


# ---------------------------------------------------------------------------
# 10. Attention Box chunks
# ---------------------------------------------------------------------------
def make_attention_chunks(l2: dict, pdf_stem: str, ch_map: dict,
                          pages: list[dict] | None = None) -> list[dict]:
    attn_data = l2.get("attention")
    if not attn_data:
        return []

    chunks = []
    for i, block in enumerate(attn_data.get("attention_blocks", [])):
        page_idx = block.get("page_index", 0)
        page_num = page_idx + 1

        content_spans = block.get("dikkat_content_spans", [])
        full_text_raw = block.get("full_text", "")
        if not full_text_raw and content_spans:
            full_text_raw = " ".join(
                s.get("text", "").replace("\xad", "") for s in content_spans
                if s.get("text", "").strip().lower() != "dikkat"
            )

        if not full_text_raw:
            continue

        # Find surrounding section as warning_topic
        box = block.get("dikkat_box_drawing", {})
        y_pos = box.get("y1", 0) if box else 0
        warning_topic = ""
        if pages:
            warning_topic = _find_surrounding_context(page_num, y_pos, pages)

        full_text = f"DIKKAT -- {warning_topic}: {full_text_raw.strip()}" if warning_topic else f"DIKKAT: {full_text_raw.strip()}"

        ch = ch_map.get(page_num, {})
        ch_info = get_chapter_info(ch)

        chunks.append({
            "chunk_id": f"{pdf_stem}__p{page_num:03d}_attention_{i}",
            "text": full_text,
            "metadata": {
                "source_pdf": f"{pdf_stem}.pdf",
                "pdf_stem": pdf_stem,
                "page_start": page_num,
                "page_end": page_num,
                "section_title": "Dikkat",
                "chunk_type": "attention_box",
                "is_warning": True,
                "warning_topic": warning_topic,
                "word_count": len(full_text.split()),
                **ch_info,
            },
        })
    return chunks


# ---------------------------------------------------------------------------
# 11. Definition Box chunks
# ---------------------------------------------------------------------------
def make_definition_chunks(l2: dict, pdf_stem: str, ch_map: dict) -> list[dict]:
    def_data = l2.get("definition")
    if not def_data:
        return []

    chunks = []
    for i, block in enumerate(def_data.get("definition_boxes", [])):
        page_idx = block.get("page_index", 0)
        page_num = page_idx + 1
        full_text_raw = block.get("full_text", "")

        if not full_text_raw:
            continue

        # Extract defined_term: text before first colon, or first bold span
        defined_term = ""
        raw_stripped = full_text_raw.strip()
        if ":" in raw_stripped:
            defined_term = raw_stripped.split(":")[0].strip()
        elif ";" in raw_stripped:
            defined_term = raw_stripped.split(";")[0].strip()

        full_text = f"TANIM -- {defined_term}: {raw_stripped}" if defined_term else f"TANIM: {raw_stripped}"

        ch = ch_map.get(page_num, {})
        ch_info = get_chapter_info(ch)

        chunks.append({
            "chunk_id": f"{pdf_stem}__p{page_num:03d}_definition_{i}",
            "text": full_text,
            "metadata": {
                "source_pdf": f"{pdf_stem}.pdf",
                "pdf_stem": pdf_stem,
                "page_start": page_num,
                "page_end": page_num,
                "section_title": "Tanim",
                "chunk_type": "definition_box",
                "defined_term": defined_term,
                "aliases": "[]",
                "word_count": len(full_text.split()),
                **ch_info,
            },
        })
    return chunks


# ---------------------------------------------------------------------------
# 12. Internet Box chunks
# ---------------------------------------------------------------------------
def make_internet_chunks(l2: dict, pdf_stem: str, ch_map: dict) -> list[dict]:
    inet_data = l2.get("internet")
    if not inet_data:
        return []

    chunks = []
    for i, block in enumerate(inet_data.get("internet_boxes", [])):
        page_idx = block.get("page_index", 0)
        page_num = page_idx + 1
        full_text_raw = block.get("full_text", "")

        if not full_text_raw:
            continue

        # Extract URL if present
        url_match = re.search(r'https?://\S+|www\.\S+', full_text_raw)
        url = url_match.group(0).rstrip(".,;)") if url_match else ""

        section_title = block.get("section_title", "")
        full_text = f"INTERNET KAYNAGI -- {section_title}: {full_text_raw.strip()}" if section_title else f"INTERNET KAYNAGI: {full_text_raw.strip()}"

        ch = ch_map.get(page_num, {})
        ch_info = get_chapter_info(ch)

        chunks.append({
            "chunk_id": f"{pdf_stem}__p{page_num:03d}_internet_{i}",
            "text": full_text,
            "metadata": {
                "source_pdf": f"{pdf_stem}.pdf",
                "pdf_stem": pdf_stem,
                "page_start": page_num,
                "page_end": page_num,
                "section_title": "Internet Kaynagi",
                "chunk_type": "internet_box",
                "url": url,
                "word_count": len(full_text.split()),
                **ch_info,
            },
        })
    return chunks


# ---------------------------------------------------------------------------
# Context finder for tables/figures (surrounding section title from layout_json)
# ---------------------------------------------------------------------------
def _find_surrounding_context(page_num: int, y_pos: float,
                               pages: list[dict]) -> str:
    """Find the nearest section header above the given y position on a page."""
    page_data = None
    for p in pages:
        if p["page_number"] == page_num:
            page_data = p
            break
    if not page_data:
        return ""

    best_header = ""
    best_y = -1
    for block in page_data.get("blocks", []):
        if block.get("type") in ("Section-header", "Title"):
            by = block.get("y2", 0)
            if by <= y_pos and by > best_y:
                best_y = by
                best_header = block.get("text", "").strip()

    if not best_header:
        for prev_pnum in range(page_num - 1, max(page_num - 4, 0), -1):
            for p in pages:
                if p["page_number"] == prev_pnum:
                    for block in reversed(p.get("blocks", [])):
                        if block.get("type") in ("Section-header", "Title"):
                            return block.get("text", "").strip()
                    break

    return best_header


# ---------------------------------------------------------------------------
# 13. Table chunks (with surrounding context)
# ---------------------------------------------------------------------------
def make_table_chunks(l2: dict, pdf_stem: str, ch_map: dict,
                      pages: list[dict] | None = None) -> list[dict]:
    tbl_data = l2.get("table")
    if not tbl_data:
        return []

    chunks = []
    for i, block in enumerate(tbl_data.get("tables", [])):
        page_idx = block.get("page_index", 0)
        page_num = page_idx + 1

        caption = block.get("caption_span", {})
        caption_text = caption.get("text", "") if caption else ""
        full_text_raw = block.get("full_text", "")

        crop = block.get("crop", {})
        y_pos = crop.get("y1", 0) if crop else 0
        context_section = ""
        if pages:
            context_section = _find_surrounding_context(page_num, y_pos, pages)

        tablo_match = re.match(r"Tablo\s+(\d+)\.(\d+)", caption_text)
        table_no = f"{tablo_match.group(1)}.{tablo_match.group(2)}" if tablo_match else ""

        text_parts = []
        if table_no and caption_text:
            text_parts.append(f"TABLO {table_no} -- {caption_text}")
        elif caption_text:
            text_parts.append(f"TABLO -- {caption_text}")
        else:
            text_parts.append("TABLO")
        if context_section:
            text_parts.append(f"KONU BAGLAMI: {context_section}")
        if full_text_raw:
            text_parts.append(f"TABLO ICERIGI: {full_text_raw}")

        full_text = "\n".join(text_parts).strip()
        if not full_text or full_text == "TABLO":
            continue

        ch = ch_map.get(page_num, {})
        ch_info = get_chapter_info(ch)

        chunks.append({
            "chunk_id": f"{pdf_stem}__p{page_num:03d}_table_{i}",
            "text": full_text,
            "metadata": {
                "source_pdf": f"{pdf_stem}.pdf",
                "pdf_stem": pdf_stem,
                "page_start": page_num,
                "page_end": page_num,
                "section_title": caption_text or "Tablo",
                "chunk_type": "table_block",
                "table_number": table_no,
                "context_source": context_section,
                "comparison_entities": "[]",
                "word_count": len(full_text.split()),
                **ch_info,
            },
        })
    return chunks


# ---------------------------------------------------------------------------
# 14. Figure chunks (with surrounding context)
# ---------------------------------------------------------------------------
def make_figure_chunks(l2: dict, pdf_stem: str, ch_map: dict,
                       pages: list[dict] | None = None) -> list[dict]:
    fig_data = l2.get("figure")
    if not fig_data:
        return []

    chunks = []
    for i, block in enumerate(fig_data.get("figures", [])):
        page_idx = block.get("page_index", 0)
        page_num = page_idx + 1

        caption = block.get("caption_span", {})
        caption_text = caption.get("text", "") if caption else ""
        kaynak = block.get("kaynak_span")
        kaynak_text = kaynak.get("text", "") if kaynak else ""

        crop = block.get("crop", {})
        y_pos = crop.get("y1", 0) if crop else 0
        context_section = ""
        if pages:
            context_section = _find_surrounding_context(page_num, y_pos, pages)

        sekil_match = re.match(r"[Ss]ekil\s+(\d+)\.(\d+)", caption_text)
        fig_no = f"{sekil_match.group(1)}.{sekil_match.group(2)}" if sekil_match else ""
        image_file = f"page_{page_idx:04d}.png"

        parts = []
        if fig_no and caption_text:
            parts.append(f"SEKIL {fig_no} -- {caption_text}")
        elif caption_text:
            parts.append(f"SEKIL -- {caption_text}")
        else:
            parts.append("SEKIL")
        if context_section:
            parts.append(f"KONU BAGLAMI: {context_section}")
        parts.append("KAVRAMLAR: ")

        full_text = "\n".join(parts).strip()
        if not full_text or full_text == "SEKIL":
            continue

        ch = ch_map.get(page_num, {})
        ch_info = get_chapter_info(ch)

        chunks.append({
            "chunk_id": f"{pdf_stem}__p{page_num:03d}_figure_{i}",
            "text": full_text,
            "metadata": {
                "source_pdf": f"{pdf_stem}.pdf",
                "pdf_stem": pdf_stem,
                "page_start": page_num,
                "page_end": page_num,
                "section_title": caption_text or "Sekil",
                "chunk_type": "figure_block",
                "figure_number": fig_no,
                "image_file": image_file,
                "context_source": context_section,
                "word_count": len(full_text.split()),
                **ch_info,
            },
        })
    return chunks


# ---------------------------------------------------------------------------
# 15. Relate Life chunks
# ---------------------------------------------------------------------------
def make_relate_life_chunks(l2: dict, pdf_stem: str, ch_map: dict) -> list[dict]:
    rl_data = l2.get("relate_life")
    if not rl_data:
        return []

    chunks = []
    for i, block in enumerate(rl_data.get("relate_life_blocks", [])):
        page_indices = block.get("page_indices", [])
        page_start = (min(page_indices) + 1) if page_indices else 1
        page_end = (max(page_indices) + 1) if page_indices else page_start

        title = block.get("title", "")
        body = block.get("body_text", "")
        source = block.get("source", "")
        ch_no = block.get("chapter_no", 0)

        parts = []
        if title:
            parts.append(f"YASAMLA ILISKILENDIR -- {title}")
        else:
            parts.append("YASAMLA ILISKILENDIR")
        if body:
            parts.append(f"GOVDE: {body}")
        if source:
            parts.append(f"KAYNAK: {source}")

        full_text = "\n".join(parts).strip()
        if not full_text or full_text == "YASAMLA ILISKILENDIR":
            continue

        ch = ch_map.get(page_start, {})
        ch_info = get_chapter_info(ch)
        if ch_no:
            ch_info["bolum_no"] = ch_no

        chunks.append({
            "chunk_id": f"{pdf_stem}__p{page_start:03d}_relate_life_{i}",
            "text": full_text,
            "metadata": {
                "source_pdf": f"{pdf_stem}.pdf",
                "pdf_stem": pdf_stem,
                "page_start": page_start,
                "page_end": page_end,
                "section_title": title or "Yasamla Iliskilendir",
                "chunk_type": "relate_life",
                "article_title": title,
                "source_citation": source,
                "word_count": len(full_text.split()),
                **ch_info,
            },
        })
    return chunks


# ---------------------------------------------------------------------------
# 16. Activity Relate chunks (from learning_outcome action_cards)
# ---------------------------------------------------------------------------
def make_activity_relate_chunks(l2: dict, pdf_stem: str, ch_map: dict) -> list[dict]:
    lo_data = l2.get("learning_outcome")
    if not lo_data:
        return []

    chunks = []
    counter = 0
    for block in lo_data.get("learning_outcomes", []):
        page_idx = block.get("page_index", 0)
        page_num = page_idx + 1
        action_cards = block.get("action_cards", [])

        ch = ch_map.get(page_num, {})
        ch_info = get_chapter_info(ch)

        for card in action_cards:
            if card.get("type") != "iliskilendir":
                continue
            card_text = card.get("text", "").strip()
            if not card_text:
                continue

            counter += 1
            section_title = block.get("outcome_text", "")[:80]
            full_text = f"ILISKILENDIR -- {section_title}: {card_text}"

            chunks.append({
                "chunk_id": f"{pdf_stem}__p{page_num:03d}_activity_relate_{counter}",
                "text": full_text,
                "metadata": {
                    "source_pdf": f"{pdf_stem}.pdf",
                    "pdf_stem": pdf_stem,
                    "page_start": page_num,
                    "page_end": page_num,
                    "section_title": "Iliskilendir Etkinligi",
                    "chunk_type": "activity_relate",
                    "question_type": "iliskilendirme",
                    "has_answer": False,
                    "word_count": len(full_text.split()),
                    **ch_info,
                },
            })
    return chunks


# ---------------------------------------------------------------------------
# 17. Activity Share chunks (from learning_outcome action_cards)
# ---------------------------------------------------------------------------
def make_activity_share_chunks(l2: dict, pdf_stem: str, ch_map: dict) -> list[dict]:
    lo_data = l2.get("learning_outcome")
    if not lo_data:
        return []

    chunks = []
    counter = 0
    for block in lo_data.get("learning_outcomes", []):
        page_idx = block.get("page_index", 0)
        page_num = page_idx + 1
        action_cards = block.get("action_cards", [])

        ch = ch_map.get(page_num, {})
        ch_info = get_chapter_info(ch)

        for card in action_cards:
            if card.get("type") != "anlat_paylas":
                continue
            card_text = card.get("text", "").strip()
            if not card_text:
                continue

            counter += 1
            section_title = block.get("outcome_text", "")[:80]
            full_text = f"ANLAT/PAYLAS -- {section_title}: {card_text}"

            chunks.append({
                "chunk_id": f"{pdf_stem}__p{page_num:03d}_activity_share_{counter}",
                "text": full_text,
                "metadata": {
                    "source_pdf": f"{pdf_stem}.pdf",
                    "pdf_stem": pdf_stem,
                    "page_start": page_num,
                    "page_end": page_num,
                    "section_title": "Anlat/Paylas Etkinligi",
                    "chunk_type": "activity_share",
                    "question_type": "anlat_paylas",
                    "has_answer": False,
                    "word_count": len(full_text.split()),
                    **ch_info,
                },
            })
    return chunks


# ---------------------------------------------------------------------------
# Cross-reference enrichment
# ---------------------------------------------------------------------------
def _build_section_page_index(section_chunks: list[dict]) -> list[dict]:
    """Build a sorted list of (page_start, page_end, section_id, section_title) from section_content chunks."""
    entries = []
    for ch in section_chunks:
        m = ch["metadata"]
        entries.append({
            "page_start": m["page_start"],
            "page_end": m["page_end"],
            "section_id": m.get("section_id", ""),
            "section_title": m.get("section_title", ""),
            "bolum_no": m.get("bolum_no", 0),
        })
    entries.sort(key=lambda e: e["page_start"])
    return entries


def _find_section_for_page(page_num: int, section_index: list[dict]) -> dict | None:
    """Find the section that covers the given page number."""
    best = None
    for entry in section_index:
        if entry["page_start"] <= page_num <= entry["page_end"]:
            best = entry
        elif entry["page_start"] <= page_num:
            best = entry
    return best


def enrich_cross_references(all_chunks: list[dict]) -> list[dict]:
    """Add section_id cross-references to widget chunks and link quiz answers to questions."""
    section_chunks = [c for c in all_chunks if c["metadata"]["chunk_type"] == "section_content"]
    section_index = _build_section_page_index(section_chunks)

    widget_types = {"attention_box", "definition_box", "internet_box",
                    "table_block", "figure_block", "learning_outcome"}

    for chunk in all_chunks:
        ct = chunk["metadata"]["chunk_type"]

        if ct in widget_types:
            page = chunk["metadata"]["page_start"]
            sec = _find_section_for_page(page, section_index)
            if sec:
                chunk["metadata"]["section_id"] = sec["section_id"]
                chunk["metadata"]["parent_section_title"] = sec["section_title"]

    answer_keys = {}
    for c in all_chunks:
        if c["metadata"].get("chunk_type") != "quiz_answer_key":
            continue
        m = c["metadata"]
        key = m.get("bolum_no") or m.get("chapter_page_start", 0)
        if key:
            answer_keys[key] = c

    for chunk in all_chunks:
        if chunk["metadata"]["chunk_type"] == "quiz_mcq":
            m = chunk["metadata"]
            bolum = m.get("bolum_no") or m.get("chapter_page_start", 0)
            q_num = m.get("question_number", "")
            ak = answer_keys.get(bolum)
            if ak and q_num:
                for line in ak["text"].split("\n"):
                    if line.strip().startswith(f"{q_num}."):
                        parts = line.split("Dogru cevap:")
                        if len(parts) > 1:
                            chunk["metadata"]["correct_answer"] = parts[1].strip().split()[0] if parts[1].strip() else ""
                        break

    return all_chunks


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def clean_legacy_rag_chunks(output_dir: Path) -> None:
    """Remove pre-structured export artifacts so only the new format remains."""
    if not output_dir.exists():
        return
    for p in output_dir.glob("chunks_ch*.jsonl"):
        try:
            p.unlink()
            log.info("Removed legacy %s", p.name)
        except OSError as e:
            log.warning("Could not remove %s: %s", p, e)
    for name in ("chunks_enriched.jsonl", "structured_chunks.jsonl", "structured_chunk_stats.json"):
        p = output_dir / name
        if p.exists():
            try:
                p.unlink()
                log.info("Removed %s", name)
            except OSError as e:
                log.warning("Could not remove %s: %s", p, e)


def export_structured_chunks(chunks: list[dict], output_dir: Path, pdf_stem: str):
    """
    Canonical RAG output: rag_chunks/chunks.jsonl (structured schema).
    Also chunk_stats.json and per-bolum structured_chNN.jsonl.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_legacy_rag_chunks(output_dir)

    combined = output_dir / "chunks.jsonl"
    with open(combined, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    log.info("Wrote %d chunks -> %s", len(chunks), combined)

    by_chapter = defaultdict(list)
    for chunk in chunks:
        bolum = chunk["metadata"].get("bolum_no", 0)
        by_chapter[bolum].append(chunk)

    for bolum, ch_chunks in sorted(by_chapter.items()):
        fname = f"structured_ch{bolum:02d}.jsonl"
        ch_path = output_dir / fname
        with open(ch_path, "w", encoding="utf-8") as f:
            for chunk in ch_chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        log.info("  Bolum %d: %d chunks -> %s", bolum, len(ch_chunks), fname)

    by_type = defaultdict(int)
    for c in chunks:
        by_type[c["metadata"]["chunk_type"]] += 1

    stats = {
        "format": "structured_v2",
        "pdf_stem": pdf_stem,
        "total_chunks": len(chunks),
        "by_type": dict(sorted(by_type.items())),
        "by_chapter": {str(k): len(v) for k, v in sorted(by_chapter.items())},
        "total_words": sum(c["metadata"]["word_count"] for c in chunks),
    }
    stats_path = output_dir / "chunk_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    log.info("Stats: %d chunks, %d words across %d types",
             stats["total_chunks"], stats["total_words"], len(by_type))
    for ct, count in sorted(by_type.items()):
        log.info("  %-30s %4d", ct, count)

    return stats


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def process(
    pdf_output_dir: Path,
    layer_dir: Path | None = None,
    max_words: int = 800,
    min_words: int = 80,
):
    pdf_stem = pdf_output_dir.name
    ld = layer_dir or pdf_output_dir

    log.info("Loading Layer 1 JSON from %s/layer1_json/", ld)
    l1 = load_layer1(ld)

    log.info("Loading Layer 2 JSON from %s/layer2_json/", ld)
    l2 = load_layer2(ld)

    log.info("Loading layout_json from %s/layout_json/", pdf_output_dir)
    pages = load_layout_pages(pdf_output_dir)

    log.info("Loading chapters from %s/summary.json", pdf_output_dir)
    chapters = load_chapters(pdf_output_dir)

    ch_map = build_chapter_map(chapters) if chapters else {}

    all_chunks = []

    log.info("Generating book_index chunks...")
    all_chunks.extend(make_book_index_chunks(l1, pdf_stem))

    log.info("Generating chapter_card chunks...")
    all_chunks.extend(make_chapter_card_chunks(l1, pdf_stem))

    log.info("Generating section_summary chunks...")
    all_chunks.extend(make_section_summary_chunks(l1, pdf_stem))

    log.info("Building answer lookup...")
    answer_lookup = build_answer_lookup(l1)

    log.info("Generating quiz_mcq chunks...")
    all_chunks.extend(make_quiz_mcq_chunks(l1, pdf_stem, answer_lookup))

    log.info("Generating answer_key chunks...")
    all_chunks.extend(make_answer_key_chunks(l1, pdf_stem))

    log.info("Generating learning_outcome chunks...")
    all_chunks.extend(make_learning_outcome_chunks(l2, pdf_stem, ch_map))

    log.info("Generating section_content chunks...")
    all_chunks.extend(
        make_section_content_chunks(
            pages, chapters, pdf_stem, max_words=max_words, min_words=min_words
        )
    )

    log.info("Generating attention_box chunks...")
    all_chunks.extend(make_attention_chunks(l2, pdf_stem, ch_map, pages))

    log.info("Generating definition_box chunks...")
    all_chunks.extend(make_definition_chunks(l2, pdf_stem, ch_map))

    log.info("Generating internet_box chunks...")
    all_chunks.extend(make_internet_chunks(l2, pdf_stem, ch_map))

    log.info("Generating table_block chunks...")
    all_chunks.extend(make_table_chunks(l2, pdf_stem, ch_map, pages))

    log.info("Generating figure_block chunks...")
    all_chunks.extend(make_figure_chunks(l2, pdf_stem, ch_map, pages))

    log.info("Generating relate_life chunks...")
    all_chunks.extend(make_relate_life_chunks(l2, pdf_stem, ch_map))

    log.info("Generating activity_relate chunks...")
    all_chunks.extend(make_activity_relate_chunks(l2, pdf_stem, ch_map))

    log.info("Generating activity_share chunks...")
    all_chunks.extend(make_activity_share_chunks(l2, pdf_stem, ch_map))

    # layout_json: local_templates + classified answer-key pages (legacy enhanced_export logic)
    import enhanced_export as _ee

    log.info("Generating layout_json local_template chunks...")
    for c in _ee.generate_template_chunks(pages, pdf_stem, chapters):
        old_ct = c["metadata"].get("chunk_type", "")
        c["metadata"]["chunk_type"] = LAYOUT_TEMPLATE_TO_STRUCTURED.get(old_ct, old_ct)
        all_chunks.append(c)

    log.info("Generating special page chunks from layout classification...")
    all_chunks.extend(_ee.generate_layer1_special_chunks(pages, chapters, pdf_stem))

    log.info("Generating quiz/summary page chunks from layout (semantic pass)...")
    sem = _ee.semantic_chunk_by_chapter(
        pages, chapters, pdf_stem, max_words=max_words, min_words=min_words
    )
    for c in sem:
        ct = c["metadata"].get("chunk_type", "")
        if ct in ("quiz", "summary"):
            if ct == "quiz":
                c["metadata"]["chunk_type"] = "quiz_page"
            else:
                c["metadata"]["chunk_type"] = "section_summary_page"
            all_chunks.append(c)

    log.info("Enriching cross-references...")
    all_chunks = enrich_cross_references(all_chunks)

    # Link activity chunk IDs back to their parent learning_outcome chunks
    log.info("Linking activities to learning_outcome chunks...")
    activity_types = {"activity_relate", "activity_share"}
    lo_chunks = [c for c in all_chunks if c["metadata"]["chunk_type"] == "learning_outcome"]
    act_chunks = [c for c in all_chunks if c["metadata"]["chunk_type"] in activity_types]
    for lo in lo_chunks:
        lo_page = lo["metadata"]["page_start"]
        lo_bolum = lo["metadata"].get("bolum_no", 0)
        linked = [
            a["chunk_id"] for a in act_chunks
            if a["metadata"]["page_start"] == lo_page
            and a["metadata"].get("bolum_no", 0) == lo_bolum
        ]
        if linked:
            lo["metadata"]["linked_activities"] = json.dumps(linked, ensure_ascii=False)

    all_chunks.sort(key=lambda c: (c["metadata"]["page_start"], c["chunk_id"]))

    output_dir = pdf_output_dir / "rag_chunks"
    stats = export_structured_chunks(all_chunks, output_dir, pdf_stem)

    return all_chunks, stats


def main():
    ap = argparse.ArgumentParser(description="Structured RAG chunker (16 chunk types)")
    ap.add_argument("pdf_output_dir", type=Path, help="Path to PDF output directory (with layout_json/)")
    ap.add_argument("--layer-dir", type=Path, default=None,
                    help="Directory containing layer1_json/ and layer2_json/ (default: same as pdf_output_dir)")
    ap.add_argument("--max-words", type=int, default=800, help="Max words per section_content chunk")
    ap.add_argument("--min-words", type=int, default=80, help="Min words before merge for section_content")
    args = ap.parse_args()

    if not args.pdf_output_dir.exists():
        log.error("Directory not found: %s", args.pdf_output_dir)
        sys.exit(1)

    process(
        args.pdf_output_dir,
        args.layer_dir,
        max_words=args.max_words,
        min_words=args.min_words,
    )


if __name__ == "__main__":
    main()
