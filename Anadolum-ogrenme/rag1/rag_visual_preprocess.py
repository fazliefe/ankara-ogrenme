#!/usr/bin/env python3
"""
Step 1: Filter out garbage visual crops from visual_refs.

Reads the visual_refs JSON + source page images, crops each bbox, and applies
heuristic filters to discard decorative/useless images (page numbers, solid
backgrounds, tiny icons, thin header bars, etc.).

Outputs a cleaned visual_refs JSON with only meaningful visuals.

Usage:
    python rag_visual_preprocess.py [--threshold 0.5] [--preview]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

CHROMA_DIR = Path(__file__).parent / "chroma_db"
OUTPUT_ENHANCED = Path(__file__).parent.parent / "output_enhanced"
PREVIEW_DIR = Path(__file__).parent / "preprocess_preview"

# --- Filter thresholds ---
MIN_WIDTH = 150          # px — anything narrower is likely an icon or page number
MIN_HEIGHT = 150         # px — same
MIN_AREA = 50_000        # px² — minimum meaningful area
MAX_ASPECT_RATIO = 8.0   # width/height or height/width — reject thin strips
MIN_STD_DEV = 25.0       # pixel std deviation — below this = mostly solid color
MIN_EDGE_DENSITY = 0.02  # fraction of "edge" pixels — below = blank/solid
MIN_UNIQUE_COLORS = 50   # unique colors in downsampled image — below = too simple


def compute_edge_density(gray: np.ndarray) -> float:
    """Simple edge detection: fraction of pixels with high gradient."""
    # Sobel-like gradient approximation
    dx = np.abs(np.diff(gray.astype(np.int16), axis=1))
    dy = np.abs(np.diff(gray.astype(np.int16), axis=0))
    # Threshold: pixel difference > 30
    edge_x = (dx > 30).sum()
    edge_y = (dy > 30).sum()
    total_pixels = gray.shape[0] * gray.shape[1]
    return (edge_x + edge_y) / (2 * total_pixels)


def count_unique_colors(img: Image.Image, sample_size: int = 100) -> int:
    """Count unique colors in a downsampled version of the image."""
    small = img.resize((sample_size, sample_size), Image.NEAREST)
    pixels = np.array(small).reshape(-1, 3) if len(np.array(small).shape) == 3 else np.array(small).reshape(-1, 1)
    unique = len(set(map(tuple, pixels.tolist())))
    return unique


def is_meaningful(img: Image.Image) -> tuple[bool, list[str]]:
    """
    Check if a cropped image is meaningful content (table, diagram, figure)
    vs garbage (page number, solid bar, decorative element).

    Returns (is_meaningful, list_of_reasons_if_rejected).
    """
    reasons = []

    w, h = img.size

    # Size filters
    if w < MIN_WIDTH:
        reasons.append(f"too_narrow ({w}px < {MIN_WIDTH}px)")
    if h < MIN_HEIGHT:
        reasons.append(f"too_short ({h}px < {MIN_HEIGHT}px)")
    if w * h < MIN_AREA:
        reasons.append(f"too_small ({w*h}px² < {MIN_AREA}px²)")

    # Aspect ratio — reject very thin strips (headers, footers, bars)
    aspect = max(w / h, h / w)
    if aspect > MAX_ASPECT_RATIO:
        reasons.append(f"extreme_aspect_ratio ({aspect:.1f} > {MAX_ASPECT_RATIO})")

    # Convert to grayscale for analysis
    gray = np.array(img.convert("L"), dtype=np.float32)

    # Standard deviation — solid colors have very low std
    std = gray.std()
    if std < MIN_STD_DEV:
        reasons.append(f"low_variance (std={std:.1f} < {MIN_STD_DEV})")

    # Edge density — meaningful content has edges (text, lines, borders)
    edge_density = compute_edge_density(gray.astype(np.uint8))
    if edge_density < MIN_EDGE_DENSITY:
        reasons.append(f"low_edge_density ({edge_density:.4f} < {MIN_EDGE_DENSITY})")

    # Unique colors — solid or near-solid images have very few
    n_colors = count_unique_colors(img)
    if n_colors < MIN_UNIQUE_COLORS:
        reasons.append(f"few_colors ({n_colors} < {MIN_UNIQUE_COLORS})")

    # Must fail at least 2 checks to be rejected (single borderline case = keep)
    is_good = len(reasons) < 2
    return is_good, reasons


def find_visual_refs_file() -> Path | None:
    """Find the visual_refs JSON in chroma_db/."""
    for f in CHROMA_DIR.glob("*_visual_refs.json"):
        return f
    return None


def get_pdf_stem_from_refs(refs_path: Path) -> str:
    """Extract pdf_stem from filename like 'pdf_stem_visual_refs.json'."""
    return refs_path.stem.replace("_visual_refs", "")


def main():
    parser = argparse.ArgumentParser(description="Filter garbage visual crops")
    parser.add_argument("--threshold", type=int, default=2,
                        help="Min number of failed checks to reject (default: 2)")
    parser.add_argument("--preview", action="store_true",
                        help="Save accepted/rejected crops to preprocess_preview/ for inspection")
    args = parser.parse_args()

    refs_path = find_visual_refs_file()
    if refs_path is None:
        print("No visual_refs JSON found in chroma_db/. Run rag_index.py first.")
        return

    pdf_stem = get_pdf_stem_from_refs(refs_path)
    images_dir = OUTPUT_ENHANCED / pdf_stem / "images"

    with open(refs_path) as f:
        visual_refs = json.load(f)

    total_refs = sum(len(v) for v in visual_refs.values())
    print(f"Processing {total_refs} visual refs from {len(visual_refs)} chunks...")
    print(f"Source images: {images_dir}")

    if args.preview:
        (PREVIEW_DIR / "accepted").mkdir(parents=True, exist_ok=True)
        (PREVIEW_DIR / "rejected").mkdir(parents=True, exist_ok=True)

    cleaned_refs = {}
    stats = {"total": 0, "accepted": 0, "rejected": 0, "error": 0}
    reject_reasons_count: dict[str, int] = {}

    for chunk_id, refs in visual_refs.items():
        kept = []
        for ref in refs:
            stats["total"] += 1
            image_file = ref.get("image_file", "")
            bbox = ref.get("bbox", [])
            src_path = images_dir / image_file

            if not src_path.exists() or len(bbox) != 4:
                stats["error"] += 1
                continue

            try:
                img = Image.open(src_path)
                cropped = img.crop((bbox[0], bbox[1], bbox[2], bbox[3]))

                meaningful, reasons = is_meaningful(cropped)

                ref_type = ref.get("type", "unknown")
                page = ref.get("page", "?")
                crop_name = f"{chunk_id}_{ref_type}_{page}.png"

                if meaningful:
                    stats["accepted"] += 1
                    kept.append(ref)
                    if args.preview:
                        cropped.save(PREVIEW_DIR / "accepted" / crop_name)
                else:
                    stats["rejected"] += 1
                    for r in reasons:
                        tag = r.split(" ")[0]
                        reject_reasons_count[tag] = reject_reasons_count.get(tag, 0) + 1
                    if args.preview:
                        cropped.save(PREVIEW_DIR / "rejected" / crop_name)
                    print(f"  ✗ REJECTED {crop_name}: {', '.join(reasons)}")

            except Exception as e:
                stats["error"] += 1
                print(f"  ! ERROR {image_file}: {e}")

        if kept:
            cleaned_refs[chunk_id] = kept

    # Save cleaned refs
    out_path = CHROMA_DIR / f"{pdf_stem}_visual_refs_cleaned.json"
    with open(out_path, "w") as f:
        json.dump(cleaned_refs, f, ensure_ascii=False, indent=2)

    # Summary
    print(f"\n{'='*50}")
    print(f"RESULTS:")
    print(f"{'='*50}")
    print(f"  Total refs:    {stats['total']}")
    print(f"  Accepted:      {stats['accepted']} ({stats['accepted']/max(stats['total'],1)*100:.0f}%)")
    print(f"  Rejected:      {stats['rejected']} ({stats['rejected']/max(stats['total'],1)*100:.0f}%)")
    print(f"  Errors:        {stats['error']}")
    print(f"  Chunks with visuals: {len(cleaned_refs)} (was {len(visual_refs)})")

    if reject_reasons_count:
        print(f"\nRejection reasons:")
        for reason, count in sorted(reject_reasons_count.items(), key=lambda x: -x[1]):
            print(f"  {reason}: {count}")

    print(f"\nCleaned refs saved → {out_path}")
    if args.preview:
        print(f"Preview images saved → {PREVIEW_DIR}/")


if __name__ == "__main__":
    main()
