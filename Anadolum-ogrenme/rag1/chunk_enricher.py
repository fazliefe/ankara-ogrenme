#!/usr/bin/env python3
"""
Chunk Enricher (Local): add summary_visual_pairs to chunks WITHOUT API calls.

For each chunk that has visual_refs (tables/figures):
  1. Extract the text context around each visual reference
  2. Create a summary_visual_pair: { context_text, visual_ref }
  3. Write enriched chunk to chunks_enriched.jsonl

This pairs each table/figure with its surrounding text context so the RAG
pipeline can show "here is what this table/figure is about" + the cropped image.

Usage:
    python chunk_enricher.py ../output_enhanced/bilisim_sistemleri-.../
    python chunk_enricher.py ../output_enhanced/bilisim_sistemleri-.../ --rebuild
"""

import argparse
import json
import re
from pathlib import Path


def safe_json_loads(line: str) -> dict | None:
    """Parse a JSON line, fixing common control-character issues."""
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(line, strict=False)
    except json.JSONDecodeError:
        pass
    cleaned = re.sub(r'[\x00-\x1f]', ' ', line)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def load_layout_page(layout_dir: Path, page_num: int) -> dict | None:
    """Load a single page's layout JSON."""
    page_path = layout_dir / f"page_{page_num:04d}.json"
    if not page_path.exists():
        return None
    with open(page_path, encoding="utf-8") as f:
        return json.load(f)


def get_text_near_bbox(page_data: dict, bbox: list, char_limit: int = 500) -> str:
    """Get text from blocks that are near (above) a visual bbox on the page."""
    if not page_data or not bbox or len(bbox) < 4:
        return ""

    blocks = page_data.get("blocks", [])
    visual_y1 = bbox[1]

    text_blocks = [
        b for b in blocks
        if b["type"] in ("Text", "Section-header", "Title", "Caption", "List-item")
        and b.get("text", "").strip()
    ]
    text_blocks.sort(key=lambda b: b["y1"])

    above = [b for b in text_blocks if b["y2"] <= visual_y1 + 50]

    parts = []
    total_chars = 0
    for b in reversed(above):
        text = b.get("text", "").strip()
        if not text:
            continue
        remaining = char_limit - total_chars
        if len(text) > remaining:
            if remaining > 50:
                parts.insert(0, text[-remaining:])
            break
        parts.insert(0, text)
        total_chars += len(text)

    return " ".join(parts).strip()


def get_text_below_bbox(page_data: dict, bbox: list, char_limit: int = 200) -> str:
    """Get text from blocks below a visual bbox."""
    if not page_data or not bbox or len(bbox) < 4:
        return ""

    blocks = page_data.get("blocks", [])
    visual_y2 = bbox[3]

    text_blocks = [
        b for b in blocks
        if b["type"] in ("Text", "Caption")
        and b.get("text", "").strip()
    ]
    text_blocks.sort(key=lambda b: b["y1"])

    below = [b for b in text_blocks if b["y1"] >= visual_y2 - 50]

    parts = []
    total_chars = 0
    for b in below:
        text = b.get("text", "").strip()
        if not text:
            continue
        remaining = char_limit - total_chars
        if len(text) > remaining:
            if remaining > 50:
                parts.append(text[:remaining])
            break
        parts.append(text)
        total_chars += len(text)

    return " ".join(parts).strip()


def build_visual_context(ref: dict, layout_dir: Path) -> str:
    """Build a context description for a visual reference."""
    page_num = ref.get("page", 0)
    bbox = ref.get("bbox", [])
    ref_type = ref.get("type", "unknown")

    page_data = load_layout_page(layout_dir, page_num)
    if not page_data:
        return ""

    above_text = get_text_near_bbox(page_data, bbox, char_limit=400)
    below_text = get_text_below_bbox(page_data, bbox, char_limit=150)

    context_parts = []
    if above_text:
        context_parts.append(above_text)
    if below_text:
        context_parts.append(below_text)

    return " ".join(context_parts).strip()


def enrich_chunk(chunk: dict, layout_dir: Path) -> dict:
    """Add summary_visual_pairs to a chunk based on layout context."""
    metadata = chunk.get("metadata", {})
    visual_refs = metadata.get("visual_refs", [])

    if not visual_refs:
        metadata["summary_visual_pairs"] = []
        return chunk

    pairs = []
    for ref in visual_refs:
        ref_type = ref.get("type", "unknown")

        if ref_type in ("table", "figure", "activity_box"):
            context = build_visual_context(ref, layout_dir)
            if context and len(context) > 30:
                pairs.append({
                    "context_text": context[:600],
                    "visual_ref": ref,
                })

    metadata["summary_visual_pairs"] = pairs
    return chunk


def enrich_all(pdf_output_dir: str, rebuild: bool = False):
    pdf_output_dir = Path(pdf_output_dir)
    chunks_path = pdf_output_dir / "rag_chunks" / "chunks.jsonl"
    enriched_path = pdf_output_dir / "rag_chunks" / "chunks_enriched.jsonl"
    layout_dir = pdf_output_dir / "layout_json"

    if not chunks_path.exists():
        raise FileNotFoundError(f"No chunks.jsonl at {chunks_path}")
    if not layout_dir.exists():
        raise FileNotFoundError(f"No layout_json/ at {layout_dir}")

    if enriched_path.exists() and not rebuild:
        print(f"chunks_enriched.jsonl already exists. Use --rebuild to overwrite.")
        return

    with open(chunks_path, encoding="utf-8") as f:
        chunks = []
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = safe_json_loads(line)
            if obj is None:
                print(f"  WARNING: skipping unparseable line {line_no}")
                continue
            chunks.append(obj)

    print(f"Loaded {len(chunks)} chunks from {chunks_path}")
    print(f"Layout JSONs: {layout_dir}")

    enriched = []
    pairs_total = 0
    chunks_with_pairs = 0

    for i, chunk in enumerate(chunks):
        chunk = enrich_chunk(chunk, layout_dir)
        enriched.append(chunk)

        n_pairs = len(chunk.get("metadata", {}).get("summary_visual_pairs", []))
        if n_pairs > 0:
            pairs_total += n_pairs
            chunks_with_pairs += 1

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(chunks)}] processed")

    with open(enriched_path, "w", encoding="utf-8") as f:
        for chunk in enriched:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"\n{'='*50}")
    print(f"DONE")
    print(f"{'='*50}")
    print(f"  Total chunks:          {len(enriched)}")
    print(f"  Chunks with pairs:     {chunks_with_pairs}")
    print(f"  Total visual pairs:    {pairs_total}")
    print(f"  Output: {enriched_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enrich chunks with visual context pairs")
    parser.add_argument("pdf_output_dir", help="Path to PDF output directory (containing rag_chunks/ and layout_json/)")
    parser.add_argument("--rebuild", action="store_true", help="Overwrite existing enriched file")
    args = parser.parse_args()
    enrich_all(args.pdf_output_dir, rebuild=args.rebuild)
