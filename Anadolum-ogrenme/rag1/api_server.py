#!/usr/bin/env python3
"""REST API for frontend-next: same RAG pipeline as Gradio (rag_query.RAGQuery)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).parent / ".env")

from rag_query import RAGQuery, AgentMode

app = FastAPI(title="Anadolum RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_rag: RAGQuery | None = None


def get_rag() -> RAGQuery:
    global _rag
    if _rag is None:
        _rag = RAGQuery()
    return _rag


def default_pdf_stem() -> str | None:
    env = os.environ.get("RAG_DEFAULT_PDF_STEM", "").strip()
    if env:
        return env
    cols = get_rag().list_collections()
    return cols[0] if cols else None


def page_start_from_source(pages_field: str) -> int:
    m = re.search(r"s\.(\d+)", pages_field or "")
    return int(m.group(1)) if m else 1


def sources_to_frontend(sources: list[dict], pdf_stem: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for s in sources:
        p = page_start_from_source(s.get("pages", ""))
        key = (pdf_stem, p)
        if key in seen:
            continue
        seen.add(key)
        label = s.get("section") or s.get("chapter") or pdf_stem
        out.append(
            {
                "metadata": {
                    "source_file": f"{pdf_stem} — {label}".strip(" —"),
                    "page": p - 1,
                }
            }
        )
    return out


def resources_from_sources(sources: list[dict], pdf_stem: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for s in sources:
        p = page_start_from_source(s.get("pages", ""))
        key = (pdf_stem, p)
        if key in seen:
            continue
        seen.add(key)
        out.append({"file": pdf_stem, "page": p})
    return out


def split_learning_path_sections(answer: str) -> tuple[str, str, str]:
    """Best-effort split for three UI cards (topic / weekly / quiz)."""
    text = (answer or "").strip()
    if not text:
        return "—", "—", "—"
    parts = re.split(r"\n(?=#{1,3}\s)", text)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) >= 3:
        return parts[0], parts[1], "\n\n".join(parts[2:])
    if len(parts) == 2:
        return parts[0], parts[1], "—"
    return text, "—", "—"


def looks_like_mcq_paste(text: str) -> bool:
    return bool(re.search(r"[A-Da-d]\)\s", text))


# --- Request models ---


class ChatTurn(BaseModel):
    role: str
    content: str


class AskBody(BaseModel):
    question: str
    chat_history: list[ChatTurn] = Field(default_factory=list)
    mode: str = "general"
    session_id: str | None = None
    username: str | None = None
    pdf_stem: str | None = None


class SummarizeBody(BaseModel):
    text: str
    summary_type: str = "standard"
    pdf_stem: str | None = None


class LearningPathBody(BaseModel):
    topic: str
    student_level: str = "orta"
    pdf_stem: str | None = None


# --- Routes ---


@app.get("/status")
def status() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask(body: AskBody) -> dict[str, Any]:
    rag = get_rag()
    pdf = (body.pdf_stem or "").strip() or default_pdf_stem()
    if not pdf:
        return {"answer": "Indekslenmis PDF koleksiyonu bulunamadi.", "sources": []}

    q = body.question.strip()
    if not q:
        return {"answer": "Lutfen bir soru veya konu girin.", "sources": []}

    top_k = 5
    agent_mode = AgentMode.DERS
    num_questions = 5

    if body.mode == "exam":
        if looks_like_mcq_paste(q):
            agent_mode = AgentMode.DERS
        else:
            agent_mode = AgentMode.SORU
            num_questions = 5
    elif body.mode == "general":
        agent_mode = AgentMode.DERS
        top_k = 5
    else:
        agent_mode = AgentMode.DERS

    result = rag.query(
        q,
        pdf_stem=pdf,
        top_k=top_k,
        mode=agent_mode,
        num_questions=num_questions,
    )
    sources = sources_to_frontend(result.get("sources") or [], pdf)
    return {"answer": result.get("answer", ""), "sources": sources}


@app.post("/agent/ask")
def agent_ask(body: AskBody) -> dict[str, Any]:
    rag = get_rag()
    pdf = (body.pdf_stem or "").strip() or default_pdf_stem()
    if not pdf:
        return {"answer": "Indekslenmis PDF koleksiyonu bulunamadi.", "sources": []}

    q = body.question.strip()
    if not q:
        return {"answer": "Lutfen bir soru veya konu girin.", "sources": []}

    result = rag.query(
        q,
        pdf_stem=pdf,
        top_k=8,
        mode=AgentMode.DERS,
        num_questions=5,
    )
    sources = sources_to_frontend(result.get("sources") or [], pdf)
    return {"answer": result.get("answer", ""), "sources": sources}


@app.post("/summarize")
def summarize(body: SummarizeBody) -> dict[str, str]:
    rag = get_rag()
    pdf = (body.pdf_stem or "").strip() or default_pdf_stem()
    if not pdf:
        return {"summary": "Indekslenmis PDF koleksiyonu bulunamadi."}

    text = body.text.strip()
    if not text:
        return {"summary": "Ozetlenecek metin bos."}

    result = rag.query(
        text,
        pdf_stem=pdf,
        top_k=6,
        mode=AgentMode.OZET,
        num_questions=5,
    )
    return {"summary": result.get("answer", "")}


@app.post("/learning-path")
def learning_path(body: LearningPathBody) -> dict[str, Any]:
    rag = get_rag()
    pdf = (body.pdf_stem or "").strip() or default_pdf_stem()
    if not pdf:
        return {
            "topic_map": "Indekslenmis PDF koleksiyonu bulunamadi.",
            "weekly_plan": "—",
            "quiz_suggestions": "—",
            "resources": [],
        }

    topic = body.topic.strip()
    if not topic:
        return {
            "topic_map": "Lutfen bir konu girin.",
            "weekly_plan": "—",
            "quiz_suggestions": "—",
            "resources": [],
        }

    result = rag.query(
        topic,
        pdf_stem=pdf,
        top_k=8,
        mode=AgentMode.PLAN,
        num_questions=5,
    )
    answer = result.get("answer", "")
    topic_map, weekly_plan, quiz_suggestions = split_learning_path_sections(answer)
    resources = resources_from_sources(result.get("sources") or [], pdf)
    return {
        "topic_map": topic_map,
        "weekly_plan": weekly_plan,
        "quiz_suggestions": quiz_suggestions,
        "resources": resources,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)
