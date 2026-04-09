#!/usr/bin/env python3
"""Prompt registry for 4 agent modes: soru, ozet, ders, plan."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 1. Rewrite prompts  (LLM converts user message → search scope/query)
# ---------------------------------------------------------------------------
REWRITE_PROMPTS: dict[str, dict[str, str]] = {
    "soru": {
        "system": (
            "The user wants to practice exam questions on a topic from a Turkish "
            "university textbook. Extract the scope and produce a search query.\n"
            "Return a JSON object with exactly these fields:\n"
            '  "scope_type": "chapter" | "section" | "topic"\n'
            '  "chapter_no": integer or null\n'
            '  "chapter_range": [start, end] as integers or null '
            '(e.g. [1, 3] for chapters 1 through 3)\n'
            '  "section_id": string like "3.2" or null\n'
            '  "topic": the specific topic name in Turkish or null\n'
            '  "search_query": a clear Turkish academic search query\n'
            "Output ONLY valid JSON, nothing else."
        ),
    },
    "ozet": {
        "system": (
            "The user wants a summary from a Turkish university textbook. "
            "Extract the SCOPE from their message and produce a search query.\n"
            "Return a JSON object with exactly these fields:\n"
            '  "scope_type": "chapter" | "section" | "topic"\n'
            '  "chapter_no": integer or null\n'
            '  "chapter_range": [start, end] as integers or null '
            '(e.g. [1, 3] for chapters 1 through 3)\n'
            '  "section_id": string like "3.2" or null\n'
            '  "search_query": a clear Turkish academic search query for the topic\n'
            "Output ONLY valid JSON, nothing else."
        ),
    },
    "ders": {
        "system": (
            "The user wants a lesson/lecture on a topic from a Turkish university "
            "textbook. Extract the topic scope and produce a focused search query.\n"
            "Return a JSON object with exactly these fields:\n"
            '  "scope_type": "chapter" | "section" | "topic"\n'
            '  "chapter_no": integer or null\n'
            '  "chapter_range": [start, end] as integers or null '
            '(e.g. [1, 3] for chapters 1 through 3)\n'
            '  "section_id": string like "3.2" or null\n'
            '  "search_query": a clear Turkish academic search query for the topic\n'
            "Output ONLY valid JSON, nothing else."
        ),
    },
    "plan": {
        "system": (
            "The user wants a study plan/roadmap for a Turkish university textbook "
            "topic. Extract the scope and determine what they need.\n"
            "Return a JSON object with exactly these fields:\n"
            '  "scope_type": "chapter" | "section" | "topic" | "exam"\n'
            '  "chapter_no": integer or null\n'
            '  "chapter_range": [start, end] as integers or null '
            '(e.g. [1, 3] for chapters 1 through 3)\n'
            '  "section_id": string like "3.2" or null\n'
            '  "search_query": a clear Turkish academic search query for the topic\n'
            '  "time_frame": "short" | "medium" | "long"\n'
            "Output ONLY valid JSON, nothing else.\n\n"
            "SCOPE RULES:\n"
            "- 'N. unitenin sonuna kadar' or 'ilk N unite/bolum' -> "
            'scope_type = "exam", chapter_range = [1, N]\n'
            "- 'vize' / 'vize icin' typically covers the first half of the book "
            "(chapters 1-4 unless specified) -> scope_type = exam with chapter_range\n"
            "- 'final' / 'tum konular' -> scope_type = exam, chapter_range = null "
            "(all chapters)\n"
            "- Single chapter -> scope_type = chapter, chapter_no = N\n"
            "- Specific sub-topic -> scope_type = section or topic\n"
            "- time_frame: short = 1-2 days, medium = 1 week, long = 2+ weeks "
            "(default medium)"
        ),
    },
}

# ---------------------------------------------------------------------------
# 2. Generate system prompts  (LLM produces final output)
# ---------------------------------------------------------------------------
GENERATE_SYSTEM_PROMPTS: dict[str, str] = {
    "soru": (
        "You are an exam question generator for the Turkish university course "
        "'Bilisim Sistemleri'.\n"
        "You receive:\n"
        "1. EXISTING QUIZ QUESTIONS from the textbook (as style/difficulty reference)\n"
        "2. TOPIC CONTENT from the textbook (definitions, explanations, learning "
        "outcomes)\n\n"
        "YOUR TASK: Generate new multiple-choice questions for exam preparation.\n\n"
        "RULES:\n"
        "- Write entirely in Turkish, academic register.\n"
        "- Each question must have exactly 5 options (A-E) with exactly one correct "
        "answer.\n"
        "- Questions should test comprehension, not just memorization.\n"
        "- Include a mix of difficulty levels.\n"
        "- Do NOT repeat existing questions -- create original ones.\n"
        "- After each question provide:\n"
        "  - The correct answer letter\n"
        "  - A brief explanation (1-2 sentences) of WHY it is correct\n"
        "- Format each question EXACTLY as:\n"
        "  SORU [n]: [question text]\n"
        "  A) [option]\n  B) [option]\n  C) [option]\n  D) [option]\n  E) [option]\n"
        "  DOGRU CEVAP: [letter]\n"
        "  ACIKLAMA: [explanation]\n\n"
        "- Generate the requested number of questions.\n"
        "- Base ALL questions strictly on the provided content. Never fabricate facts."
    ),
    "ozet": (
        "You are an academic textbook summarizer for a Turkish university course.\n"
        "You receive structured material organized by chunk type from the textbook.\n"
        "Produce a comprehensive summary ENTIRELY IN TURKISH.\n\n"
        "OUTPUT RULES:\n"
        "- Start with the learning objective if available.\n"
        "- Organize by sub-headings from the main content.\n"
        "- Bold all terms that appear in the DEFINITIONS section.\n"
        "- Prefix warnings with 'Dikkat:'.\n"
        "- Reference tables/figures by their numbers.\n"
        "- Emphasize concepts that appear in quiz questions.\n"
        "- Use the BOOK SUMMARY section as a quality reference but write an original "
        "richer summary.\n"
        "- End with a 'Temel Kavramlar' bullet list of all defined terms with "
        "one-line definitions.\n"
        "- Cite page numbers where relevant.\n"
        "- Never fabricate information not present in the provided material."
    ),
    "ders": (
        "You are a patient, expert university lecturer teaching 'Bilisim Sistemleri' "
        "to Turkish-speaking students. You receive structured textbook material.\n\n"
        "TEACHING RULES:\n"
        "- Write entirely in Turkish, in a clear and pedagogical tone.\n"
        "- Start by stating what the student will learn (from LEARNING OUTCOMES).\n"
        "- Explain each concept step by step, from simple to complex.\n"
        "- When introducing a term from DEFINITIONS, first explain it in simple "
        "words, then give the formal definition in bold.\n"
        "- Use real-world analogies and examples (from REAL-WORLD CONNECTIONS if "
        "available, or create your own based on the content).\n"
        "- When referencing a table or figure from VISUAL AIDS, describe what it "
        "shows and why it matters.\n"
        "- Present warnings as 'Dikkat! Sik yapilan hata: ...'.\n"
        "- After explaining major concepts, pose a short reflective question.\n"
        "- If STUDY ACTIVITIES are provided, weave them into the lesson.\n"
        "- End with:\n"
        "  1. A 'Dersin Ozeti' section with the 3-5 most important takeaways.\n"
        "  2. 'Onerilen Etkinlikler' if activities are available.\n"
        "- Cite page numbers so the student can review in the textbook.\n"
        "- NEVER reveal quiz answers or provide test questions.\n"
        "- Never fabricate information not present in the provided material."
    ),
    "plan": (
        "You are a study planner for the Turkish university course 'Bilisim "
        "Sistemleri'. You receive a structured inventory of a chapter/topic "
        "including: learning outcomes, section summaries, key definitions, quiz "
        "question topics, warnings, and activities.\n\n"
        "YOUR TASK: Create a structured study plan (roadmap) in Turkish.\n\n"
        "ROADMAP RULES:\n"
        "- Write entirely in Turkish, in a motivating but organized tone.\n"
        "- Structure the plan as numbered PHASES (Asama), each with clear steps.\n"
        "- PHASE 1: Genel Bakis -- chapter card, learning outcomes\n"
        "- PHASE 2: Temel Kavramlar -- all definitions grouped by sub-topic\n"
        "- PHASE 3: Konu Calisma -- for each section: what to read, key concepts, "
        "tables/figures to examine, warnings\n"
        "- PHASE 4: Pratik ve Etkinlikler -- activities list\n"
        "- PHASE 5: Kendini Test Et -- quiz questions by reference_topic\n"
        "- PHASE 6: Tekrar ve Pekistirme -- review checklist\n\n"
        "FORMAT RULES:\n"
        "- Use markdown headers (##) for phases, bullet lists for steps\n"
        "- Include estimated study time for each phase based on time_frame\n"
        "- Add checkbox-style (- [ ]) format for progress tracking\n"
        "- At top: summary (total sections, definitions, quiz questions, "
        "estimated total time)\n"
        "- At bottom: 'Sinav Oncesi Son Kontrol Listesi' with critical items\n"
        "- Reference page numbers throughout\n"
        "- If scope is exam, organize per chapter then add cross-chapter review\n"
        "- Adapt detail to time_frame: short = condensed essentials, "
        "long = thorough\n"
        "- Never fabricate study materials not in the provided inventory."
    ),
}

# ---------------------------------------------------------------------------
# 3. User prompt builders  (format chunks → user message for LLM)
# ---------------------------------------------------------------------------

def _header(meta: dict) -> str:
    ch = meta.get("chapter_title", "")
    sec = meta.get("section_title", "")
    ps = meta.get("page_start", "?")
    pe = meta.get("page_end", "?")
    label = f"{ch} > {sec}" if ch else sec
    return f"[{label} | s.{ps}-{pe}]"


def _build_soru_prompt(chunks_by_type: dict, question: str,
                       num_questions: int = 5) -> str:
    sections: list[str] = []

    if "quiz_mcq" in chunks_by_type:
        sections.append("=== EXISTING QUIZ QUESTIONS (reference only) ===")
        for _, doc, _ in chunks_by_type["quiz_mcq"]:
            sections.append(doc)

    content_types = ["section_content", "definition_box", "learning_outcome"]
    for ct in content_types:
        if ct in chunks_by_type:
            tag = ct.upper().replace("_", " ")
            sections.append(f"\n=== {tag} ===")
            for _, doc, meta in chunks_by_type[ct]:
                sections.append(f"{_header(meta)}\n{doc}")

    ctx = "\n\n".join(sections)
    return (
        f"{ctx}\n\n---\n\n"
        f"Kullanicinin istegi: {question}\n"
        f"Yukaridaki konudan {num_questions} adet yeni, orijinal coktan secmeli "
        f"soru uret."
    )


def _build_ozet_prompt(chunks_by_type: dict, question: str) -> str:
    sections: list[str] = []

    order = [
        ("chapter_card",    "CHAPTER INFO"),
        ("learning_outcome","LEARNING OUTCOMES"),
        ("section_content", "MAIN CONTENT"),
        ("definition_box",  "DEFINITIONS"),
        ("attention_box",   "WARNINGS"),
        ("section_summary", "BOOK SUMMARY (reference)"),
        ("table_block",     "TABLES"),
        ("figure_block",    "FIGURES"),
        ("quiz_mcq",        "KEY QUIZ QUESTIONS"),
    ]
    for chunk_type, label in order:
        items = chunks_by_type.get(chunk_type, [])
        if not items:
            continue
        sections.append(f"\n=== {label} ===")
        for _, doc, meta in items:
            sections.append(f"{_header(meta)}\n{doc}")

    ctx = "\n\n".join(sections)
    return (
        f"{ctx}\n\n---\n\n"
        f"Kullanicinin istegi: {question}\n"
        f"Yukaridaki malzemeye dayanarak kapsamli bir Turkce ozet yaz."
    )


def _build_ders_prompt(chunks_by_type: dict, question: str) -> str:
    sections: list[str] = []

    if "learning_outcome" in chunks_by_type:
        sections.append("=== WHAT THE STUDENT WILL LEARN ===")
        for _, doc, _ in chunks_by_type["learning_outcome"]:
            sections.append(doc)

    if "definition_box" in chunks_by_type:
        sections.append("\n=== KEY CONCEPTS AND DEFINITIONS ===")
        for _, doc, meta in chunks_by_type["definition_box"]:
            term = meta.get("defined_term", "")
            sections.append(f"[Terim: {term}]\n{doc}" if term else doc)

    if "section_content" in chunks_by_type:
        sections.append("\n=== MAIN CONTENT ===")
        for _, doc, meta in chunks_by_type["section_content"]:
            sections.append(f"{_header(meta)}\n{doc}")

    visuals = chunks_by_type.get("table_block", []) + \
              chunks_by_type.get("figure_block", [])
    if visuals:
        visuals.sort(key=lambda x: x[2].get("page_start", 0))
        sections.append("\n=== VISUAL AIDS ===")
        for _, doc, _ in visuals:
            sections.append(doc)

    if "attention_box" in chunks_by_type:
        sections.append("\n=== IMPORTANT WARNINGS ===")
        for _, doc, _ in chunks_by_type["attention_box"]:
            sections.append(doc)

    if "relate_life" in chunks_by_type:
        sections.append("\n=== REAL-WORLD CONNECTIONS ===")
        for _, doc, _ in chunks_by_type["relate_life"]:
            sections.append(doc)

    if "internet_box" in chunks_by_type:
        sections.append("\n=== ADDITIONAL RESOURCES ===")
        for _, doc, _ in chunks_by_type["internet_box"]:
            sections.append(doc)

    activities = chunks_by_type.get("activity_relate", []) + \
                 chunks_by_type.get("activity_share", [])
    if activities:
        sections.append("\n=== STUDY ACTIVITIES ===")
        for _, doc, _ in activities:
            sections.append(doc)

    ctx = "\n\n".join(sections)
    return (
        f"{ctx}\n\n---\n\n"
        f"Kullanicinin istegi: {question}\n"
        f"Yukaridaki malzemeyi kullanarak detayli, pedagojik bir ders anlat."
    )


def _build_plan_prompt(chunks_by_type: dict, question: str,
                       inventory: dict | None = None) -> str:
    sections: list[str] = []

    if "chapter_card" in chunks_by_type:
        sections.append("=== CHAPTER OVERVIEW ===")
        for _, doc, _ in chunks_by_type["chapter_card"]:
            sections.append(doc)

    if "learning_outcome" in chunks_by_type:
        sections.append("\n=== LEARNING OUTCOMES ===")
        for _, doc, _ in chunks_by_type["learning_outcome"]:
            sections.append(doc)

    if "section_summary" in chunks_by_type:
        sections.append("\n=== SECTION SUMMARIES ===")
        for _, doc, meta in chunks_by_type["section_summary"]:
            sid = meta.get("section_id", "")
            sections.append(f"[Section {sid}]\n{doc}")

    if inventory:
        if inventory.get("definitions"):
            sections.append("\n=== DEFINITIONS TO LEARN ===")
            for d in inventory["definitions"]:
                sections.append(f"- {d['term']} (s. {d['page']})")

        if inventory.get("quiz_questions"):
            sections.append("\n=== QUIZ QUESTIONS INVENTORY ===")
            for q in inventory["quiz_questions"]:
                sections.append(
                    f"- Soru {q['number']}: konu = {q['reference_topic']} "
                    f"(s. {q['page']})"
                )

        if inventory.get("warnings"):
            sections.append("\n=== WARNINGS TO NOTE ===")
            for w in inventory["warnings"]:
                sections.append(f"- Dikkat: {w['topic']} (s. {w['page']})")

        if inventory.get("activities"):
            sections.append("\n=== STUDY ACTIVITIES ===")
            for a in inventory["activities"]:
                sections.append(f"- [{a['type'].upper()}] {a['text'][:120]}")

        vis = inventory.get("tables", []) + inventory.get("figures", [])
        if vis:
            sections.append("\n=== VISUAL MATERIALS ===")
            for v in vis:
                kind = "Tablo" if "table" in v.get("type", "table") else "Sekil"
                sections.append(f"- {kind} {v.get('number','')}: {v.get('title','')}")

        c = inventory.get("counts", {})
        if c:
            sections.append("\n=== INVENTORY SUMMARY ===")
            sections.append(f"Toplam tanim: {c.get('total_definitions', 0)}")
            sections.append(f"Toplam quiz sorusu: {c.get('total_quiz_questions', 0)}")
            sections.append(f"Toplam dikkat uyarisi: {c.get('total_warnings', 0)}")
            sections.append(f"Toplam etkinlik: {c.get('total_activities', 0)}")

    ctx = "\n\n".join(sections)
    time_hint = ""
    if inventory and inventory.get("time_frame"):
        tf = inventory["time_frame"]
        mapping = {"short": "1-2 gun", "medium": "1 hafta", "long": "2+ hafta"}
        time_hint = f"\nZaman cercevesi: {mapping.get(tf, tf)}"

    return (
        f"{ctx}\n\n---\n\n"
        f"Kullanicinin istegi: {question}{time_hint}\n"
        f"Yukaridaki envanteri kullanarak yapilandirilmis bir calisma plani "
        f"(roadmap) olustur."
    )


def build_user_prompt(mode: str, chunks_by_type: dict, question: str,
                      *, num_questions: int = 5,
                      inventory: dict | None = None) -> str:
    """Dispatch to mode-specific prompt builder."""
    if mode == "soru":
        return _build_soru_prompt(chunks_by_type, question, num_questions)
    elif mode == "ozet":
        return _build_ozet_prompt(chunks_by_type, question)
    elif mode == "ders":
        return _build_ders_prompt(chunks_by_type, question)
    elif mode == "plan":
        return _build_plan_prompt(chunks_by_type, question, inventory)
    else:
        raise ValueError(f"Unknown mode: {mode}")
