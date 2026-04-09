#!/usr/bin/env python3
"""Mode-aware RAG query pipeline with 4 agent modes:
   soru (quiz generation), ozet (summary), ders (lecture), plan (roadmap).
   LLM: Anthropic Claude (text-only).
"""

import argparse
import json
import os
import re
from collections import defaultdict
from enum import Enum
from pathlib import Path

import numpy as np

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

if os.environ.get("HF_API_KEY") and not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = os.environ["HF_API_KEY"]

import anthropic
import chromadb
from huggingface_hub import InferenceClient
from prompts import (
    REWRITE_PROMPTS,
    GENERATE_SYSTEM_PROMPTS,
    build_user_prompt,
)

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_DIR = Path(__file__).parent / "chroma_db"

CLAUDE_MODEL = "claude-sonnet-4-20250514"
LLM_API_KEY_ENV = "ANTHROPIC_API_KEY"


# ---------------------------------------------------------------------------
# Agent mode enum
# ---------------------------------------------------------------------------
class AgentMode(str, Enum):
    SORU = "soru"
    OZET = "ozet"
    DERS = "ders"
    PLAN = "plan"




# ---------------------------------------------------------------------------
# Targeted keyword patterns (unchanged from original)
# ---------------------------------------------------------------------------
TARGETED_PATTERNS_PAGE_TYPE = {
    "quiz_answer_key_page": [
        "quiz cevap", "quiz yanit", "quiz anahtari",
        "neler ogrendik cevap", "neler ogrendik yanit", "neler ogrendik anahtar",
        "sinav cevap", "test cevap", "degerlendirme cevap",
    ],
    "research_answer_key_page": [
        "arastirma cevap", "arastirma yanit", "arastirma anahtar",
        "arastirmaniz cevap",
    ],
    "table_of_contents_page": [
        "icerik tablosu", "icindekiler", "unite listesi",
    ],
    "chapter_opener_page": [
        "unite giris", "bolum giris", "unite baslangic",
    ],
    "summary_page": [
        "ozet", "neler ogrendik", "bolum ozeti",
    ],
}

TARGETED_PATTERNS_CHUNK_TYPE = {
    "quiz_mcq": [
        "soru", "quiz", "test", "neler ogrendik", "sinav", "coktan secmeli",
    ],
    "quiz_answer_key": [
        "quiz cevap", "quiz yanit", "yanit anahtari", "cevap anahtari",
        "neler ogrendik cevap", "dogru cevap",
    ],
    "activity_research": [
        "arastir cevap", "arastir yanit", "arastirma sonuc", "arastirma cevap",
    ],
    "activity_relate": [
        "iliskilendir", "iliskilendirme", "iliskilendir etkinlik",
    ],
    "activity_share": [
        "anlat", "paylas", "anlat paylas", "anlat/paylas",
    ],
    "section_summary": [
        "ozet", "bolum ozeti", "konu ozeti", "ozetle",
    ],
    "book_index": [
        "icindekiler", "kitap icerigi", "bolum listesi",
    ],
    "chapter_card": [
        "bolum karti", "unite karti", "anahtar sozcuk", "ogrenme ciktisi",
    ],
    "definition_box": [
        "tanim", "ne demek", "nedir", "anlami nedir", "kavram",
    ],
    "attention_box": [
        "dikkat", "uyari", "onemli not",
    ],
    "internet_box": [
        "internet", "web kaynak", "online kaynak", "internet kaynagi",
    ],
    "table_block": [
        "tablo", "tablo goster",
    ],
    "figure_block": [
        "sekil", "sekil goster", "grafik", "diyagram",
    ],
    "relate_life": [
        "yasamla iliskilendir", "gercek hayat ornegi", "ornek olay",
    ],
    "quiz_page": [
        "neler ogrendik", "quiz sayfasi", "test sorulari",
    ],
    "section_summary_page": [
        "bolum ozeti sayfa", "ogrenme ciktisi ozet",
    ],
}

MAX_CONTEXT_TOKENS = 15000


def _normalize_turkish(text: str) -> str:
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return text.lower().translate(tr_map)


def _detect_targeted_page_types(question: str) -> list[str]:
    q_norm = _normalize_turkish(question)
    return [pt for pt, pats in TARGETED_PATTERNS_PAGE_TYPE.items()
            if any(p in q_norm for p in pats)]


def _detect_targeted_chunk_types(question: str) -> list[str]:
    q_norm = _normalize_turkish(question)
    return [ct for ct, pats in TARGETED_PATTERNS_CHUNK_TYPE.items()
            if any(p in q_norm for p in pats)]


# ---------------------------------------------------------------------------
# Quiz card parser (for soru mode structured output)
# ---------------------------------------------------------------------------
_SORU_RE = re.compile(
    r"SORU\s*\[?\d+\]?\s*:\s*(.+?)(?=\nA\))",
    re.DOTALL,
)
_OPTIONS_RE = re.compile(r"([A-E])\)\s*(.+?)(?=(?:\n[A-E]\)|\nDOGRU CEVAP))", re.DOTALL)
_CORRECT_RE = re.compile(r"DOGRU CEVAP\s*:\s*([A-E])")
_EXPLAIN_RE = re.compile(r"ACIKLAMA\s*:\s*(.+?)(?=\nSORU|\Z)", re.DOTALL)


def _parse_quiz_cards(text: str) -> list[dict]:
    """Parse LLM quiz output into structured card dicts."""
    cards: list[dict] = []
    blocks = re.split(r"(?=SORU\s*\[?\d+\]?\s*:)", text.strip())
    for block in blocks:
        block = block.strip()
        if not block.startswith("SORU"):
            continue
        q_match = _SORU_RE.search(block)
        question_text = q_match.group(1).strip() if q_match else ""
        if not question_text:
            colon_idx = block.find(":")
            if colon_idx > 0:
                end = block.find("\nA)")
                question_text = block[colon_idx + 1:end].strip() if end > 0 else ""

        options: dict[str, str] = {}
        for m in _OPTIONS_RE.finditer(block):
            options[m.group(1)] = m.group(2).strip()

        correct_match = _CORRECT_RE.search(block)
        correct = correct_match.group(1) if correct_match else ""

        explain_match = _EXPLAIN_RE.search(block)
        explanation = explain_match.group(1).strip() if explain_match else ""

        if question_text:
            cards.append({
                "question": question_text,
                "options": options,
                "correct_answer": correct,
                "explanation": explanation,
            })
    return cards


class HFEmbedder:
    """Hugging Face Inference API embedder via InferenceClient."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
        if not token:
            raise RuntimeError("HF_TOKEN or HF_API_KEY must be set for Hugging Face embeddings.")
        self.client = InferenceClient(token=token, provider="hf-inference")

    def encode_one(self, text: str) -> list[float]:
        vec = self.client.feature_extraction(text, model=self.model_id)
        if isinstance(vec, np.ndarray):
            vec = vec.tolist()
        return vec


# ===================================================================
# RAGQuery class
# ===================================================================
class RAGQuery:
    def __init__(self, rewrite_query: bool = True):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.embedder = None
        self.rewrite_query = rewrite_query
        self.model_name = CLAUDE_MODEL

    # ------------------------------------------------------------------
    # Embedding / LLM helpers
    # ------------------------------------------------------------------
    def _ensure_model(self):
        if self.embedder is None:
            print(f"Using Hugging Face embeddings: {EMBED_MODEL}")
            self.embedder = HFEmbedder(EMBED_MODEL)

    def _get_llm_client(self) -> tuple[anthropic.Anthropic | None, str | None]:
        api_key = os.environ.get(LLM_API_KEY_ENV)
        if not api_key:
            return None, LLM_API_KEY_ENV
        return anthropic.Anthropic(api_key=api_key), None

    def _llm_call(self, system: str, user: str,
                  max_tokens: int = 256, temperature: float = 0.2) -> str | None:
        client, missing = self._get_llm_client()
        if client is None:
            return None
        try:
            resp = client.messages.create(
                model=self.model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return (resp.content[0].text or "").strip()
        except Exception as e:
            print(f"Warning: LLM call failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Rewrite stage
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_numbers_from_text(text: str) -> list[int]:
        """Pull explicit chapter/unit numbers from raw user text."""
        nums: list[int] = []
        for m in re.finditer(
            r"(\d+)\s*\.?\s*(?:unite|bolum|bölüm|ünite|kısım|kisim|chapter"
            r"|ünitenin|unitenin|bölümün|bolumun)",
            _normalize_turkish(text),
        ):
            nums.append(int(m.group(1)))
        # Also "ilk N" / "sonuna kadar"
        for m in re.finditer(
            r"(?:ilk|first)\s+(\d+)", _normalize_turkish(text)
        ):
            nums.append(int(m.group(1)))
        return sorted(set(nums))

    def _rewrite_query(self, question: str, mode: AgentMode) -> dict:
        """Return {"search_query": str, "scope": dict|None}."""
        if not self.rewrite_query or not question.strip():
            return {"search_query": question, "scope": None}

        system_prompt = REWRITE_PROMPTS[mode.value]["system"]
        raw = self._llm_call(system_prompt, question.strip())
        if not raw:
            return {"search_query": question, "scope": None}

        # Strip markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            scope = json.loads(cleaned)
        except (json.JSONDecodeError, TypeError):
            for prefix in ("Arama sorgusu:", "Sorgu:", "Yanıt:", "```"):
                if cleaned.lower().startswith(prefix.lower()):
                    cleaned = cleaned.split(":", 1)[-1].strip()
            cleaned = cleaned.strip("`").strip()
            return {"search_query": cleaned or question, "scope": None}

        # --- Scope validation: cross-check LLM output against user text ---
        explicit_nums = self._extract_numbers_from_text(question)
        if explicit_nums:
            llm_ch = scope.get("chapter_no")
            llm_range = scope.get("chapter_range")

            q_norm = _normalize_turkish(question)
            mentions_range = any(
                kw in q_norm for kw in
                ("sonuna kadar", "ilk", "arasi", "arasini", "den",
                 "vize", "midterm")
            )

            if mentions_range and len(explicit_nums) >= 1:
                # "3. ünitenin sonuna kadar" -> chapter_range [1, 3]
                max_num = max(explicit_nums)
                scope["chapter_range"] = [1, max_num]
                scope["chapter_no"] = None
                if scope.get("scope_type") not in ("exam",):
                    scope["scope_type"] = "exam"
            elif llm_ch is not None and int(llm_ch) not in explicit_nums:
                # LLM hallucinated a different chapter number
                scope["chapter_no"] = explicit_nums[0]
                if len(explicit_nums) == 2:
                    scope["chapter_range"] = [
                        explicit_nums[0], explicit_nums[-1]
                    ]
                    scope["chapter_no"] = None

        search_query = scope.get("search_query", question)
        return {"search_query": search_query, "scope": scope}

    # ------------------------------------------------------------------
    # Retrieve helpers
    # ------------------------------------------------------------------
    def list_collections(self) -> list[str]:
        return [c.name for c in self.client.list_collections()]

    def _fetch_all_chapter_chunks(self, collection,
                                  bolum_no: int) -> list[tuple]:
        """Fetch every chunk belonging to a chapter."""
        try:
            res = collection.get(
                where={"bolum_no": {"$eq": bolum_no}},
                include=["documents", "metadatas"],
            )
        except Exception:
            return []
        return list(zip(res["ids"], res["documents"], res["metadatas"]))

    def _fetch_targeted_chunks(self, collection, question: str) -> list[tuple]:
        targeted = []
        seen_ids: set[str] = set()

        for pt in _detect_targeted_page_types(question):
            try:
                res = collection.get(
                    where={"page_type": {"$eq": pt}},
                    include=["documents", "metadatas"],
                )
                for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"]):
                    if cid not in seen_ids:
                        targeted.append((cid, doc, meta))
                        seen_ids.add(cid)
            except Exception:
                pass

        for ct in _detect_targeted_chunk_types(question):
            try:
                res = collection.get(
                    where={"chunk_type": {"$eq": ct}},
                    include=["documents", "metadatas"],
                )
                for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"]):
                    if cid not in seen_ids:
                        targeted.append((cid, doc, meta))
                        seen_ids.add(cid)
            except Exception:
                pass

        return targeted

    def _fetch_section_widgets(self, collection, section_id: str) -> list[tuple]:
        if not section_id:
            return []
        widget_types = [
            "attention_box", "definition_box", "internet_box",
            "table_block", "figure_block",
            "activity_relate", "activity_share",
        ]
        widgets: list[tuple] = []
        seen: set[str] = set()
        for wt in widget_types:
            try:
                res = collection.get(
                    where={
                        "$and": [
                            {"section_id": {"$eq": section_id}},
                            {"chunk_type": {"$eq": wt}},
                        ]
                    },
                    include=["documents", "metadatas"],
                )
                for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"]):
                    if cid not in seen:
                        widgets.append((cid, doc, meta))
                        seen.add(cid)
            except Exception:
                pass
        return widgets

    def _semantic_search(self, collection, query: str,
                         top_k: int = 5) -> list[tuple]:
        self._ensure_model()
        q_emb = self.embedder.encode_one(query)
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        if not results["ids"][0]:
            return []
        return list(zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
        ))

    # ------------------------------------------------------------------
    # Scope-based retrieval (shared by ozet/ders/soru/plan)
    # ------------------------------------------------------------------
    def _resolve_chapter_range(self, collection, scope: dict | None,
                               search_query: str) -> list[int]:
        """Return a list of chapter numbers from scope.

        Handles: chapter_range ([1,3] -> [1,2,3]),
                 chapter_no (3 -> [3]),
                 fallback to semantic search.
        """
        if scope:
            cr = scope.get("chapter_range")
            if cr and isinstance(cr, list) and len(cr) == 2:
                start, end = int(cr[0]), int(cr[1])
                return list(range(start, end + 1))
            ch = scope.get("chapter_no")
            if ch is not None:
                return [int(ch)]
        hits = self._semantic_search(collection, search_query, top_k=3)
        if hits:
            bn = hits[0][2].get("bolum_no")
            if bn is not None:
                return [int(bn)]
        return []

    # ------------------------------------------------------------------
    # Retrieve (legacy-style, same for ALL modes)
    # ------------------------------------------------------------------
    def _retrieve(self, collection, question_raw: str,
                  search_query: str, scope: dict | None,
                  top_k: int = 5) -> list[tuple]:
        """Retrieve chunks using the legacy pipeline:
        targeted keywords + semantic search + sibling expansion + widgets.
        Scope (chapter_range) is used only to supplement, never to replace.
        """
        all_chunks: list[tuple] = []
        seen: set[str] = set()

        # 1. Targeted retrieval (keyword patterns on raw question)
        targeted = self._fetch_targeted_chunks(collection, question_raw)
        for c in targeted:
            if c[0] not in seen:
                all_chunks.append(c)
                seen.add(c[0])

        # 2. Semantic search
        semantic = self._semantic_search(collection, search_query, top_k=top_k)
        for c in semantic:
            if c[0] not in seen:
                all_chunks.append(c)
                seen.add(c[0])

        # 3. Sibling expansion from best semantic hit
        if semantic:
            best_meta = semantic[0][2]
            section_title = best_meta.get("section_title", "")
            chapter_page_start = best_meta.get("chapter_page_start", 0)
            section_id = best_meta.get("section_id", "")

            if section_title:
                try:
                    sib_res = collection.get(
                        where={
                            "$and": [
                                {"section_title": {"$eq": section_title}},
                                {"chapter_page_start": {"$eq": chapter_page_start}},
                            ]
                        },
                        include=["documents", "metadatas"],
                    )
                    for sid, sdoc, smeta in zip(
                        sib_res["ids"], sib_res["documents"], sib_res["metadatas"]
                    ):
                        if sid not in seen:
                            all_chunks.append((sid, sdoc, smeta))
                            seen.add(sid)
                except Exception:
                    pass

            # 4. Section-scoped widgets
            for c in self._fetch_section_widgets(collection, section_id):
                if c[0] not in seen:
                    all_chunks.append(c)
                    seen.add(c[0])

        # 5. Scope-based supplement (chapter range from rewrite)
        bolum_nos = self._resolve_chapter_range(collection, scope, search_query)
        for bn in bolum_nos:
            for c in self._fetch_all_chapter_chunks(collection, bn):
                if c[0] not in seen:
                    all_chunks.append(c)
                    seen.add(c[0])

        return all_chunks

    # ------------------------------------------------------------------
    # Group chunks by type (no filtering, no budget)
    # ------------------------------------------------------------------
    @staticmethod
    def _group_by_type(chunks: list[tuple]) -> dict[str, list[tuple]]:
        groups: dict[str, list[tuple]] = defaultdict(list)
        for c in chunks:
            ct = c[2].get("chunk_type", "unknown")
            groups[ct].append(c)
        for key in groups:
            groups[key].sort(key=lambda x: x[2].get("page_start", 0))
        return dict(groups)

    # ------------------------------------------------------------------
    # Plan-mode inventory extraction
    # ------------------------------------------------------------------
    def _build_plan_inventory(self, chunks_by_type: dict[str, list[tuple]],
                              scope: dict | None) -> dict:
        inv: dict = {
            "definitions": [],
            "quiz_questions": [],
            "warnings": [],
            "activities": [],
            "tables": [],
            "figures": [],
            "counts": {},
            "time_frame": (scope or {}).get("time_frame", "medium"),
        }

        for _, _, meta in chunks_by_type.get("definition_box", []):
            inv["definitions"].append({
                "term": meta.get("defined_term", "?"),
                "page": meta.get("page_start", "?"),
            })

        for _, _, meta in chunks_by_type.get("quiz_mcq", []):
            inv["quiz_questions"].append({
                "number": meta.get("question_number", "?"),
                "reference_topic": meta.get("reference_topic", ""),
                "page": meta.get("page_start", "?"),
            })

        for _, _, meta in chunks_by_type.get("attention_box", []):
            inv["warnings"].append({
                "topic": meta.get("warning_topic", ""),
                "page": meta.get("page_start", "?"),
            })

        for ct in ("activity_relate", "activity_share"):
            for _, doc, meta in chunks_by_type.get(ct, []):
                inv["activities"].append({
                    "type": meta.get("question_type", ct),
                    "text": (doc or "")[:120],
                })

        for _, _, meta in chunks_by_type.get("table_block", []):
            inv["tables"].append({
                "type": "table",
                "number": meta.get("table_number", ""),
                "title": meta.get("section_title", ""),
            })

        for _, _, meta in chunks_by_type.get("figure_block", []):
            inv["figures"].append({
                "type": "figure",
                "number": meta.get("figure_number", ""),
                "title": meta.get("section_title", ""),
            })

        inv["counts"] = {
            "total_definitions": len(inv["definitions"]),
            "total_quiz_questions": len(inv["quiz_questions"]),
            "total_warnings": len(inv["warnings"]),
            "total_activities": len(inv["activities"]),
        }
        return inv

    # ------------------------------------------------------------------
    # Sources extraction
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_sources(all_chunks: list[tuple]) -> list[dict]:
        sources: list[dict] = []
        for chunk_id, _, meta in all_chunks:
            sources.append({
                "chunk_id": chunk_id,
                "section": meta.get("section_title", ""),
                "chapter": meta.get("chapter_title", ""),
                "pages": f"s.{meta.get('page_start', '?')}-{meta.get('page_end', '?')}",
            })
        return sources

    # ==================================================================
    # Main query entry point
    # ==================================================================
    def query(self, question: str, pdf_stem: str | None = None,
              top_k: int = 5, mode: AgentMode = AgentMode.SORU,
              num_questions: int = 5) -> dict:
        self._ensure_model()
        question_raw = (question or "").strip()

        if pdf_stem is None:
            collections = self.list_collections()
            if not collections:
                return {
                    "answer": "No indexed PDFs found.",
                    "sources": [],
                    "question_raw": question_raw,
                    "question_search": question_raw,
                    "mode": mode.value,
                }
            pdf_stem = collections[0]

        collection = self.client.get_collection(pdf_stem)

        # ----- REWRITE -----
        rw = self._rewrite_query(question_raw, mode)
        search_query = rw["search_query"]
        scope = rw["scope"]

        # ----- RETRIEVE (legacy pipeline, same for all modes) -----
        raw_chunks = self._retrieve(
            collection, question_raw, search_query, scope, top_k=top_k,
        )

        if not raw_chunks:
            return {
                "answer": "Ilgili bilgi bulunamadi.",
                "sources": [],
                "question_raw": question_raw,
                "question_search": search_query,
                "mode": mode.value,
            }

        # Deduplicate + sort by page
        seen: set[str] = set()
        deduped: list[tuple] = []
        for c in raw_chunks:
            if c[0] not in seen:
                seen.add(c[0])
                deduped.append(c)
        all_chunks = sorted(deduped, key=lambda x: x[2].get("page_start", 0))

        # ----- GROUP BY TYPE (no filtering, no budget) -----
        chunks_by_type = self._group_by_type(all_chunks)

        # ----- SOURCES -----
        sources = self._extract_sources(all_chunks)

        # ----- BUILD USER PROMPT -----
        inventory = None
        if mode == AgentMode.PLAN:
            inventory = self._build_plan_inventory(chunks_by_type, scope)

        user_prompt = build_user_prompt(
            mode.value, chunks_by_type, question_raw,
            num_questions=num_questions, inventory=inventory,
        )

        system_prompt = GENERATE_SYSTEM_PROMPTS[mode.value]

        # ----- GENERATE (Anthropic Claude) -----
        client, missing_key = self._get_llm_client()
        if client is None:
            return {
                "answer": f"{missing_key} not set. Retrieved {len(all_chunks)} chunks.",
                "sources": sources,
                "question_raw": question_raw,
                "question_search": search_query,
                "mode": mode.value,
            }

        try:
            response = client.messages.create(
                model=self.model_name,
                max_tokens=MAX_CONTEXT_TOKENS,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            answer = response.content[0].text or ""
        except Exception as e:
            answer = f"LLM cagrisinda hata olustu: {e}"

        # ----- POST-PROCESS -----
        result: dict = {
            "answer": answer,
            "sources": sources,
            "question_raw": question_raw,
            "question_search": search_query,
            "mode": mode.value,
        }

        if mode == AgentMode.SORU:
            result["quiz_cards"] = _parse_quiz_cards(answer)

        if mode == AgentMode.PLAN and inventory:
            result["plan_meta"] = {
                "scope_type": (scope or {}).get("scope_type", ""),
                "chapter_no": (scope or {}).get("chapter_no"),
                "chapter_range": (scope or {}).get("chapter_range"),
                "time_frame": inventory.get("time_frame", "medium"),
                **inventory.get("counts", {}),
            }

        return result


# ===================================================================
# CLI entry point
# ===================================================================
def main():
    parser = argparse.ArgumentParser(description="Query RAG pipeline")
    parser.add_argument("question", help="Question / topic (in Turkish)")
    parser.add_argument("--pdf", default=None,
                        help="PDF stem to query (default: first collection)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of chunks to retrieve")
    parser.add_argument(
        "--mode", default="soru",
        choices=[m.value for m in AgentMode],
        help="Agent mode: soru/ozet/ders/plan",
    )
    parser.add_argument(
        "--num-questions", type=int, default=5,
        help="Number of quiz questions to generate (soru mode)",
    )
    parser.add_argument(
        "--no-rewrite", action="store_true",
        help="Skip LLM query rewrite",
    )
    args = parser.parse_args()

    rag = RAGQuery(rewrite_query=not args.no_rewrite)
    agent_mode = AgentMode(args.mode)
    result = rag.query(
        args.question, pdf_stem=args.pdf, top_k=args.top_k,
        mode=agent_mode, num_questions=args.num_questions,
    )

    print(f"\n[Model: {CLAUDE_MODEL}] [Mode: {args.mode}]")
    if result.get("question_search") and result["question_raw"] != result["question_search"]:
        print(f"[Arama sorgusu] {result['question_search']}")
    print("=" * 60)
    print("YANIT:")
    print("=" * 60)
    print(result["answer"])

    if result.get("quiz_cards"):
        print(f"\n[Parsed {len(result['quiz_cards'])} quiz cards]")

    if result.get("plan_meta"):
        pm = result["plan_meta"]
        print(f"\n[Plan: {pm.get('scope_type','')} | "
              f"Tanim:{pm.get('total_definitions',0)} | "
              f"Quiz:{pm.get('total_quiz_questions',0)}]")

    print("\n" + "-" * 60)
    print("KAYNAKLAR:")
    for s in result["sources"]:
        ch = f"{s['chapter']} > " if s["chapter"] else ""
        print(f"  - {ch}{s['section']} ({s['pages']})")


if __name__ == "__main__":
    main()
