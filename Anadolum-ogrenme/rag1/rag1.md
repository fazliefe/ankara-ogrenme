# RAG Option 1 — Implementation Plan

Custom Pipeline: ChromaDB + BAAI/bge-m3 + Claude API + Visual References

---

## Project Structure

```
Anadolum/
├── enhanced/
│   ├── enhanced_pipeline.py   ← layout detection + post-processing
│   ├── enhanced_export.py     ← chapter-aware chunking → chunks.jsonl
│   └── enhanced.md
├── rag1/                      ← THIS MODULE
│   ├── rag1.md                ← this plan
│   ├── ragpipe.md             ← option comparison document
│   ├── rag_index.py           ← Embed chunks → ChromaDB
│   ├── rag_query.py           ← Query → Retrieve → Crop → Claude → Answer
│   ├── app.py                 ← Gradio UI
│   └── chroma_db/             ← persistent ChromaDB + visual refs index
│       ├── chroma.sqlite3
│       └── <pdf_stem>_visual_refs.json  (one per PDF)
├── output_enhanced/           ← pipeline output (input to rag1)
│   └── <pdf_stem>/
│       ├── images/            ← page PNGs at 500 DPI (for visual cropping)
│       ├── layout_json/
│       ├── rag_chunks/
│       │   ├── chunks.jsonl   ← all chunks with metadata
│       │   ├── chunks_ch*.jsonl
│       │   └── chunk_stats.json
│       └── summary.json
├── yazilim_iceren_pdfler/     ← 18 source PDFs
├── output/                    ← base pipeline output
└── requirements.txt
```

Currently: 1 PDF processed (bilisim_sistemleri), 163 chunks, 92K words, 8 chapters.
Target: 18 PDFs, ~3,000-5,000 chunks total.

---

## What We Build

3 new files in `rag1/`, ~300 lines total:

| File | Lines | Purpose |
|------|-------|---------|
| `rag1/rag_index.py` | ~80 | Embed chunks → ChromaDB |
| `rag1/rag_query.py` | ~150 | Query → Retrieve → Crop → Claude → Answer |
| `rag1/app.py` | ~70 | Gradio UI |

---

## File 1: `rag1/rag_index.py` — Indexing

### What
Loads `chunks.jsonl` from one or all PDFs in `output_enhanced/`, embeds text with bge-m3, stores in persistent ChromaDB at `rag1/chroma_db/`.

### How

```
For each PDF in output_enhanced/:
  1. Load output_enhanced/<pdf_stem>/rag_chunks/chunks.jsonl
  2. For each chunk:
     - Embed chunk text with BAAI/bge-m3 (local, free)
     - Store in ChromaDB with metadata:
       • chunk_id, source_pdf, pdf_stem
       • page_start, page_end
       • section_title, chapter_title, chapter_page_start
       • chunk_type (section / quiz)
       • has_table, has_figure
       • block_types (as comma-separated string — ChromaDB doesn't support list metadata)
       • word_count
     - Store visual_refs as a separate JSON file (ChromaDB metadata has size limits)
  3. Persist ChromaDB to rag1/chroma_db/
  4. Save visual refs index to rag1/chroma_db/<pdf_stem>_visual_refs.json
```

### Key Decisions
- **Embedding model:** `BAAI/bge-m3` via `sentence-transformers` — 1024-dim, Turkish support, up to 8192 tokens
- **ChromaDB collection:** one collection per PDF (keeps per-book querying clean, aligns with per-book graph upgrade path)
- **Batch embedding:** embed in batches of 64 for efficiency
- **visual_refs index:** stored as `rag1/chroma_db/<pdf_stem>_visual_refs.json` — maps chunk_id → visual_refs array (bbox + page + image_file)
- **Paths:** rag_index.py reads from `../output_enhanced/` relative to its location, or accepts absolute path

### CLI
```bash
cd rag1/

# Single PDF
python rag_index.py ../output_enhanced/bilisim_sistemleri-3443-0-0-0-2109-V01_EISBN_yi/

# All PDFs
python rag_index.py ../output_enhanced/ --all

# Re-index (wipe and rebuild)
python rag_index.py ../output_enhanced/ --all --rebuild
```

---

## File 2: `rag1/rag_query.py` — Retrieval + Generation

### What
Takes a user question, retrieves relevant chunks via two-stage hierarchical retrieval, crops visual references from `output_enhanced/<pdf_stem>/images/`, sends context to Claude API, returns answer with sources.

### How

```
query(question, pdf_stem=None, top_k=5):

  Stage 1 — Vector retrieval:
    1. Embed question with bge-m3
    2. Query ChromaDB collection(s) from rag1/chroma_db/:
       - If pdf_stem specified → query that collection only
       - If None → query all collections, merge results by score
    3. Get top_k chunks

  Stage 2 — Context expansion (hierarchical metadata):
    4. For the best chunk's section_title + chapter_page_start:
       - Fetch all sibling chunks from same section
       - This gives full sub-chapter context without parent-child complexity
    5. Deduplicate (siblings may overlap with top_k results)
    6. Sort by page_start for reading order

  Stage 3 — Visual reference cropping:
    7. For chunks with has_table=True or has_figure=True:
       - Look up visual_refs from rag1/chroma_db/<pdf_stem>_visual_refs.json
       - For each ref:
           load ../output_enhanced/<pdf_stem>/images/<image_file>
           → PIL.Image.crop(bbox) → save as temp PNG
    8. Collect cropped images as list

  Stage 4 — Claude API generation:
    9. Build prompt:
       - System: "Sen bir Türk üniversite ders kitabı asistanısın..."
       - Context: retrieved chunks (in reading order, with section/chapter labels)
       - Question: user's question
       - Instructions: answer in Turkish, cite sources (book + page),
         mention if a table/figure is relevant
    10. Call Claude API (claude-sonnet-4-6 or claude-opus-4-6)
    11. Return: { answer, sources: [{chunk_id, section, chapter, pages}],
                  images: [cropped PNGs] }
```

### Key Decisions
- **Two-stage retrieval:** Stage 1 finds the best chunks; Stage 2 expands to full section context. Simple metadata filter, no parent-child index.
- **Claude model:** Start with Sonnet for speed/cost, switch to Opus for complex questions.
- **Prompt language:** Turkish system prompt — the LLM should respond in the same language as the textbooks.
- **Visual crops:** Only crop when the chunk actually has visual_refs. PIL.Image.crop() with the bbox from layout detection. Images passed to Gradio, not to Claude (saves tokens).
- **Image paths:** resolves `../output_enhanced/<pdf_stem>/images/` relative to rag1/ dir.

### CLI (for testing without UI)
```bash
cd rag1/

# Ask a question (searches all books)
python rag_query.py "Bilişim sistemi nedir?"

# Ask a specific book
python rag_query.py "E-ticaret türleri nelerdir?" --pdf bilisim_sistemleri-3443-0-0-0-2109-V01_EISBN_yi

# Adjust retrieval
python rag_query.py "Veri tabanı yönetim sistemi" --top-k 10
```

---

## File 3: `rag1/app.py` — Gradio UI

### What
Web interface: text input → answer + source citations + cropped table/figure images.

### How

```
Gradio Blocks layout:
  ┌─────────────────────────────────────────────┐
  │  [Dropdown: PDF selection (or "All books")]  │
  │  [Textbox: Sorunuzu yazın...]               │
  │  [Submit button]                             │
  ├─────────────────────────────────────────────┤
  │  Answer (Markdown)                           │
  │  ─────────────────                           │
  │  Sources: Bölüm 1, s.15-16 (BİLGİ VE...)   │
  │  ─────────────────                           │
  │  [Gallery: cropped tables/figures]           │
  └─────────────────────────────────────────────┘
```

### Key Decisions
- **Gallery component** for visual refs — shows cropped images in a scrollable grid
- **Markdown output** for the answer — supports headers, lists, bold
- **Dropdown** populated from ChromaDB collection names (one per PDF)
- **No conversation memory** in v1 — single-turn Q&A. Can add later if needed.

### CLI
```bash
cd rag1/
python app.py
# Opens at http://localhost:7860
```

---

## Dependencies

```bash
pip install chromadb sentence-transformers anthropic gradio pillow
```

---

## Execution Order

### Step 0: Install dependencies
```bash
pip install chromadb sentence-transformers anthropic gradio pillow
```

### Step 1: Process remaining 17 PDFs (if not done)
```bash
# Enhanced pipeline (skip-detection mode — reuse base output, ~2 min/PDF)
python enhanced/enhanced_pipeline.py yazilim_iceren_pdfler/ --all --skip-detection --workers 6

# Enhanced export
python enhanced/enhanced_export.py output_enhanced/ --all
```

### Step 2: Build index
```bash
cd rag1/
python rag_index.py ../output_enhanced/ --all
```

### Step 3: Test retrieval (CLI)
```bash
cd rag1/
python rag_query.py "Bilişim sistemi bileşenleri nelerdir?"
python rag_query.py "İlişkisel veritabanı nedir?" --top-k 10
```

### Step 4: Launch UI
```bash
cd rag1/
python app.py
```

---

## Cost Estimate

| Item | Cost |
|------|------|
| Embedding (bge-m3, local) | Free |
| ChromaDB (local, persistent) | Free |
| Claude API per query (~2K tokens in, ~500 out) | ~$0.01-0.03 |
| 100 queries/day | ~$1-3/day |

---

## Upgrade Path to Option 2 (LightRAG)

When retrieval quality needs improvement:
1. Keep everything above as-is
2. Add per-book LightRAG graph alongside ChromaDB in `rag1/chroma_db/`
3. Query both: vector results from ChromaDB + graph traversal from LightRAG
4. Merge and re-rank before sending to Claude
5. Same visual cropping, same Gradio UI — only the retrieval layer changes
