#!/usr/bin/env python3
"""Index RAG chunks into ChromaDB with Hugging Face embeddings."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import chromadb
from chromadb.errors import NotFoundError
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE = 32
CHROMA_DIR = Path(__file__).parent / "chroma_db"

load_dotenv(Path(__file__).parent / ".env")
if os.environ.get("HF_API_KEY") and not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = os.environ["HF_API_KEY"]


class HFEmbedder:
    """Hugging Face Inference API embedder via InferenceClient."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
        if not token:
            raise RuntimeError("HF_TOKEN or HF_API_KEY must be set for Hugging Face embeddings.")
        self.client = InferenceClient(token=token, provider="hf-inference")

    def encode(self, texts: list[str]) -> list[list[float]]:
        embeddings = []
        for text in texts:
            vec = self.client.feature_extraction(text, model=self.model_id)
            if isinstance(vec, np.ndarray):
                vec = vec.tolist()
            embeddings.append(vec)
        return embeddings


def load_chunks(chunks_path: Path) -> list[dict]:
    chunks = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def build_metadata(chunk: dict) -> dict:
    """Flatten chunk metadata for ChromaDB (strings/ints/bools only)."""
    m = chunk["metadata"]

    fields = m.get("template_fields", {})
    template_ref = (
        fields.get("table_no", "")
        or fields.get("figure_no", "")
        or ""
    )

    # Handle keywords: may be a list or already a JSON string
    keywords_raw = m.get("keywords", "")
    if isinstance(keywords_raw, list):
        keywords_raw = json.dumps(keywords_raw, ensure_ascii=False)

    return {
        "chunk_id": chunk["chunk_id"],
        "source_pdf": m["source_pdf"],
        "pdf_stem": m["pdf_stem"],
        "page_start": m["page_start"],
        "page_end": m["page_end"],
        "section_title": m.get("section_title", ""),
        "chapter_title": m.get("chapter_title", ""),
        "chapter_page_start": m.get("chapter_page_start", 0),
        "chunk_type": m.get("chunk_type", "section"),
        "template_type": m.get("template_type", ""),
        "template_ref": template_ref,
        "has_table": m.get("has_table", False),
        "has_figure": m.get("has_figure", False),
        "block_types": ",".join(m.get("block_types", [])),
        "word_count": m.get("word_count", 0),
        "page_type": m.get("page_type", "normal_content_page"),
        "classification_confidence": m.get("classification_confidence", ""),
        "classification_score": float(m.get("classification_score", 0.0)),
        # Structured chunker v2 fields
        "bolum_no": int(m.get("bolum_no", 0)),
        "section_id": m.get("section_id", ""),
        "parent_section_title": m.get("parent_section_title", ""),
        "learning_outcome_id": str(m.get("learning_outcome_id", "")),
        "learning_outcome_text": m.get("learning_outcome_text", ""),
        "question_number": str(m.get("question_number", "")),
        "question_type": m.get("question_type", ""),
        "correct_answer": m.get("correct_answer", ""),
        "reference_topic": m.get("reference_topic", ""),
        "table_number": m.get("table_number", ""),
        "figure_number": m.get("figure_number", ""),
        "context_source": m.get("context_source", ""),
        "is_warning": m.get("is_warning", False),
        # v2 enrichments
        "section_count": int(m.get("section_count", 0)),
        "chunk_source": m.get("chunk_source", ""),
        "activity_number": str(m.get("activity_number", "")),
        "has_answer": m.get("has_answer", False),
        "warning_topic": m.get("warning_topic", ""),
        "defined_term": m.get("defined_term", ""),
        "aliases": m.get("aliases", "[]"),
        "url": m.get("url", ""),
        "comparison_entities": m.get("comparison_entities", "[]"),
        "image_file": m.get("image_file", ""),
        "article_title": m.get("article_title", ""),
        "source_citation": m.get("source_citation", ""),
        "sub_chunk_index": int(m.get("sub_chunk_index", 0)),
        "pages": m.get("pages", "[]"),
        "linked_activities": m.get("linked_activities", "[]"),
        "keywords": keywords_raw,
    }


def save_visual_refs(chunks: list[dict], pdf_stem: str):
    """Save visual_refs to a separate JSON (ChromaDB can't store nested lists)."""
    refs = {}
    for chunk in chunks:
        vr = chunk["metadata"].get("visual_refs", [])
        if vr:
            refs[chunk["chunk_id"]] = vr
    out_path = CHROMA_DIR / f"{pdf_stem}_visual_refs.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(refs, f, ensure_ascii=False, indent=2)
    print(f"Saved visual refs for {len(refs)} chunks -> {out_path}")


def index(pdf_output_dir: str, rebuild: bool = False):
    pdf_output_dir = Path(pdf_output_dir)
    chunks_path = pdf_output_dir / "rag_chunks" / "chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"No chunks.jsonl at {chunks_path}")

    chunks = load_chunks(chunks_path)
    pdf_stem = chunks[0]["metadata"]["pdf_stem"]

    # Save visual refs separately
    save_visual_refs(chunks, pdf_stem)

    # ChromaDB setup
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if rebuild:
        try:
            client.delete_collection(pdf_stem)
            print(f"Deleted existing collection '{pdf_stem}'")
        except (ValueError, NotFoundError):
            pass

    collection = client.get_or_create_collection(
        name=pdf_stem,
        metadata={"hnsw:space": "cosine"},
    )

    # Check if already indexed
    if collection.count() > 0 and not rebuild:
        print(f"Collection '{pdf_stem}' already has {collection.count()} chunks. Use --rebuild to re-index.")
        return

    # Use Hugging Face Inference API for embeddings
    print(f"Using Hugging Face embeddings: {EMBED_MODEL}")
    embedder = HFEmbedder(EMBED_MODEL)

    # Batch embed and insert
    texts = [c["text"] for c in chunks]
    ids = [c["chunk_id"] for c in chunks]
    metadatas = [build_metadata(c) for c in chunks]

    print(f"Embedding {len(texts)} chunks in batches of {BATCH_SIZE}...")
    for i in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[i : i + BATCH_SIZE]
        batch_ids = ids[i : i + BATCH_SIZE]
        batch_meta = metadatas[i : i + BATCH_SIZE]

        embeddings = embedder.encode(batch_texts)

        collection.add(
            ids=batch_ids,
            embeddings=embeddings,
            documents=batch_texts,
            metadatas=batch_meta,
        )
        print(f"  Indexed batch {i // BATCH_SIZE + 1}/{(len(texts) - 1) // BATCH_SIZE + 1}", flush=True)

    print(f"Indexed {collection.count()} chunks into collection '{pdf_stem}'", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index RAG chunks into ChromaDB")
    parser.add_argument("pdf_output_dir", help="Path to PDF output directory (containing rag_chunks/)")
    parser.add_argument("--rebuild", action="store_true", help="Delete and rebuild the collection")
    args = parser.parse_args()
    index(args.pdf_output_dir, rebuild=args.rebuild)
