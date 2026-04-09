# Plan: Implement RAG Pipeline for bilisim_sistemleri

## Context
The enhanced layout pipeline has already processed `bilisim_sistemleri` PDF into 163 chunks (92K words, 8 chapters) stored in `output_enhanced/.../rag_chunks/chunks.jsonl`. We now build the RAG system (Option 1 from ragpipe.md) to query these chunks. Scope: single PDF only, no `--all` batch mode needed yet.

## Files to Create

All files go in `/Users/atakanbayil/Desktop/MIR/Anadolum/rag1/`.

---

### 1. `rag1/rag_index.py` (~80 lines)

**What:** Load chunks.jsonl → embed with bge-m3 → store in ChromaDB

**Implementation:**
- Load chunks from `../output_enhanced/bilisim_sistemleri-3443-0-0-0-2109-V01_EISBN_yi/rag_chunks/chunks.jsonl`
- Embed with `sentence-transformers` using `BAAI/bge-m3` model
- Store in persistent ChromaDB at `rag1/chroma_db/`
- One collection per PDF, collection name = `pdf_stem`
- ChromaDB metadata per chunk (flat strings/ints/bools only):
  - `chunk_id`, `source_pdf`, `pdf_stem`
  - `page_start`, `page_end` (int)
  - `section_title`, `chapter_title` (str)
  - `chapter_page_start` (int)
  - `chunk_type` (str: "section" or "quiz")
  - `has_table`, `has_figure` (bool)
  - `block_types` (str, comma-joined — ChromaDB can't store lists)
  - `word_count` (int)
- Save `visual_refs` separately to `rag1/chroma_db/<pdf_stem>_visual_refs.json` (dict: chunk_id → visual_refs array)
- Batch embed in groups of 64
- CLI: `python rag_index.py <path_to_pdf_output_dir>` with optional `--rebuild`

---

### 2. `rag1/rag_query.py` (~150 lines)

**What:** Question → embed → two-stage retrieve → crop visuals → Claude API → answer

**Implementation:**
- Load bge-m3 model + ChromaDB client on init
- `query(question, pdf_stem=None, top_k=5)`:
  - **Stage 1:** Embed question, query ChromaDB collection, get top_k results
  - **Stage 2:** Take best result's `section_title` + `chapter_page_start`, fetch all sibling chunks from same section via `collection.get(where={...})`; deduplicate with Stage 1 results; sort by `page_start`
  - **Stage 3:** For chunks with `has_table=True` or `has_figure=True`, load visual_refs JSON, crop from `../output_enhanced/<pdf_stem>/images/<image_file>` using bbox with `PIL.Image.crop()`; save temps to `rag1/cropped_refs/`
  - **Stage 4:** Build prompt (Turkish system prompt), send to Claude API via `anthropic` SDK (model: `claude-sonnet-4-6`), return `{answer, sources, images}`
- CLI mode: `python rag_query.py "Bilişim sistemi nedir?"` with `--pdf`, `--top-k` options
- Reads `ANTHROPIC_API_KEY` from environment

---

### 3. `rag1/app.py` (~70 lines)

**What:** Gradio web UI wrapping rag_query.py

**Implementation:**
- Gradio Blocks layout:
  - Dropdown: PDF selection (populated from ChromaDB collections)
  - Textbox: question input
  - Submit button
  - Markdown output: answer
  - Markdown output: sources (book, chapter, pages)
  - Gallery: cropped table/figure images
- Calls `rag_query.query()` on submit
- `python app.py` → opens at localhost:7860

---

## Execution Order

1. **Create `rag_index.py`** → test: `python rag_index.py ../output_enhanced/bilisim_sistemleri-3443-0-0-0-2109-V01_EISBN_yi/`
2. **Create `rag_query.py`** → test: `python rag_query.py "Bilişim sistemi nedir?"`
3. **Create `app.py`** → test: `python app.py`

## Dependencies to Install
```bash
pip install chromadb sentence-transformers anthropic gradio
```
(pillow, numpy already in requirements.txt)

## Verification
1. `rag_index.py` succeeds: prints "Indexed 163 chunks", `rag1/chroma_db/` dir has files, visual_refs JSON exists
2. `rag_query.py` CLI: prints answer in Turkish with source citations, cropped images saved for chunks with tables/figures
3. `app.py`: Gradio launches, dropdown shows the PDF, submit a question → see answer + sources + gallery images

## Key Input Files
- Chunks: `output_enhanced/bilisim_sistemleri-3443-0-0-0-2109-V01_EISBN_yi/rag_chunks/chunks.jsonl` (163 chunks)
- Images: `output_enhanced/bilisim_sistemleri-3443-0-0-0-2109-V01_EISBN_yi/images/page_*.png`
- Plan doc: `rag1/rag1.md`
