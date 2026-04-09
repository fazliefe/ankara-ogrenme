#!/usr/bin/env python3
"""Gradio web UI for RAG query pipeline with 4 agent modes."""

import gradio as gr
from rag_query import RAGQuery, AgentMode

_rag: RAGQuery | None = None

MODE_LABELS = {
    "soru": "Soru Uret (Sinav Hazirligi)",
    "ozet": "Ozet Cikar",
    "ders": "Ders Anlat",
    "plan": "Calisma Plani",
}


def get_rag() -> RAGQuery:
    global _rag
    if _rag is None:
        _rag = RAGQuery()
    return _rag


def answer_question(
    pdf_stem: str, question: str,
    mode: str, num_questions: int,
) -> tuple[str, str]:
    if not question.strip():
        return "Lutfen bir konu veya soru girin.", ""

    rag = get_rag()
    agent_mode = AgentMode(mode)
    result = rag.query(
        question, pdf_stem=pdf_stem, top_k=5,
        mode=agent_mode, num_questions=int(num_questions),
    )

    answer = result.get("answer", "")

    if mode == "soru" and result.get("quiz_cards"):
        n = len(result["quiz_cards"])
        answer += f"\n\n---\n*{n} adet soru uretildi.*"

    if mode == "plan" and result.get("plan_meta"):
        pm = result["plan_meta"]
        answer += (
            f"\n\n---\n*Plan: {pm.get('total_definitions',0)} tanim | "
            f"{pm.get('total_quiz_questions',0)} quiz sorusu | "
            f"{pm.get('total_warnings',0)} uyari*"
        )

    source_lines = []
    for s in result.get("sources", []):
        ch = f"{s['chapter']} > " if s["chapter"] else ""
        source_lines.append(f"- {ch}{s['section']} ({s['pages']})")
    sources_md = "\n".join(source_lines) if source_lines else "Kaynak bulunamadi."

    return answer, sources_md


def on_mode_change(mode: str):
    """Show/hide num_questions slider based on mode."""
    visible = mode == "soru"
    placeholders = {
        "soru": "Hangi konu/bolumden soru uretilsin?",
        "ozet": "Hangi konu veya bolumu ozetlememi istersin?",
        "ders": "Hangi konuyu anlatmami istersin?",
        "plan": "Hangi konu icin calisma plani olusturayim?",
    }
    return (
        gr.update(visible=visible),
        gr.update(placeholder=placeholders.get(mode, "")),
    )


def build_ui():
    tmp = RAGQuery()
    collections = tmp.list_collections()
    default_pdf = collections[0] if collections else ""

    with gr.Blocks(title="Anadolum RAG") as demo:
        gr.Markdown("# Anadolum RAG - Ders Kitabi Asistani")

        with gr.Row():
            pdf_dropdown = gr.Dropdown(
                choices=collections,
                value=default_pdf,
                label="PDF Secin",
            )
            mode_dropdown = gr.Dropdown(
                choices=list(MODE_LABELS.keys()),
                value="soru",
                label="Mod",
                info="soru=Quiz uret | ozet=Ozetle | ders=Ders anlat | plan=Calisma plani",
            )

        num_questions_slider = gr.Slider(
            minimum=3, maximum=15, value=5, step=1,
            label="Soru Sayisi",
            visible=True,
        )

        question_input = gr.Textbox(
            label="Konu / Soru",
            placeholder="Hangi konu/bolumden soru uretilsin?",
            lines=2,
        )

        submit_btn = gr.Button("Gonder", variant="primary")

        answer_output = gr.Markdown(label="Yanit")
        sources_output = gr.Markdown(label="Kaynaklar")

        mode_dropdown.change(
            fn=on_mode_change,
            inputs=[mode_dropdown],
            outputs=[num_questions_slider, question_input],
        )

        submit_btn.click(
            fn=answer_question,
            inputs=[
                pdf_dropdown, question_input,
                mode_dropdown, num_questions_slider,
            ],
            outputs=[answer_output, sources_output],
        )
        question_input.submit(
            fn=answer_question,
            inputs=[
                pdf_dropdown, question_input,
                mode_dropdown, num_questions_slider,
            ],
            outputs=[answer_output, sources_output],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch()
