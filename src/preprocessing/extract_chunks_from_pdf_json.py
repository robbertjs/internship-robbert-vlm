"""
extract_chunks_from_pdf_json.py

This script builds 'chunks' from scientific papers by:
- Extracting full text from PDF using PyMuPDF
- Matching each figure/table caption (from a JSON) to its location in the full text
- Extracting 1 sentence before and after the matched caption (as context)
- Collecting caption, context, and imageText into a structured chunk
- Writing per-paper output as a new JSON file

Supports both 'pubmed' and 'chemistry' datasets with matching folder structures under /output.

Example output per chunk:
{
    "chunk_id": "figure_3",
    "caption": "Fig. 3 Overview of the workflow...",
    "context": "The experiment begins with... Fig. 3 shows the full pipeline...",
    "imagetext": "workflow, overview, arrows, prediction"
}
"""

import os
import json
import pymupdf
import re
from pathlib import Path
from tqdm import tqdm

def normalize(text):
    """normalize text for "fuzzy" comparison: lowercase and collapse whitespace."""
    return re.sub(r'\s+', ' ', text.strip().lower())

def find_caption_context(fulltext, caption, window=1):
    """find the caption in the full text and return window sentences."""
    sentences = re.split(r'(?<=[.!?]) +', fulltext)
    norm_caption = normalize(caption)

    for i, sent in enumerate(sentences):
        if norm_caption in normalize(sent):
            start = max(0, i - window)
            end = min(len(sentences), i + window + 1)
            return " ".join(sentences[start:end]).strip()
    return None

def process_pdf_and_json(pdf_path, json_path, output_path):
    """processes a single PDF+JSON pair into structured chunks."""
    doc_id = pdf_path.stem
    doc = pymupdf.open(pdf_path)
    fulltext = "\n".join(page.get_text() for page in doc)

    with open(json_path, 'r', encoding='utf-8', errors='replace') as f:
        figures = json.load(f)

    found, skipped = 0, 0
    output_chunks = []

    for fig in figures:
        caption = fig.get("caption", "").strip()
        fig_id = fig.get("name", "X")
        fig_type = fig.get("figType", "Figure")
        image_text = " ".join(fig.get("imageText", [])).strip()

        if not caption:
            skipped += 1
            continue

        context = find_caption_context(fulltext, caption, window=1)
        if context:
            output_chunks.append({
                "chunk_id": f"{fig_type.lower()}_{fig_id}",
                "caption": caption,
                "context": context,
                "imagetext": image_text
            })
            found += 1
        else:
            skipped += 1

    if output_chunks:
        with open(output_path, "w") as out_f:
            json.dump({"pdf_id": doc_id, "chunks": output_chunks}, out_f, indent=2)

    return found, skipped

def main():
    # define paths for both datasets here
    BASE_DIR = Path("output")
    datasets = {
        "chemistry": {
            "pdf_dir": BASE_DIR / "chemistry" / "chem_bundle",
            "json_dir": BASE_DIR / "chemistry" / "json",
            "out_dir": BASE_DIR / "chemistry" / "chunks"
        },
        "pubmed": {
            "pdf_dir": BASE_DIR / "pubmed" / "pubmed_bundle",
            "json_dir": BASE_DIR / "pubmed" / "json",
            "out_dir": BASE_DIR / "pubmed" / "chunks"
        }
    }

    for domain, paths in datasets.items():
        paths["out_dir"].mkdir(parents=True, exist_ok=True)
        pdf_files = list(paths["pdf_dir"].glob("*.pdf"))

        # maatch PDFs to JSONs by file stem
        matched_ids = {
            pdf.stem: {
                "pdf": pdf,
                "json": paths["json_dir"] / f"{pdf.stem}.json",
                "out": paths["out_dir"] / f"{pdf.stem}_chunks.json"
            }
            for pdf in pdf_files
            if (paths["json_dir"] / f"{pdf.stem}.json").exists()
        }

        print(f"\n[{domain}] Matched {len(matched_ids)} PDFs with JSONs")
        total_found, total_skipped = 0, 0

        for doc_id, files in tqdm(matched_ids.items(), desc=f"Processing {domain}"):
            found, skipped = process_pdf_and_json(files["pdf"], files["json"], files["out"])
            total_found += found
            total_skipped += skipped

        print(f"[{domain}] Figures matched: {total_found}")
        print(f"[{domain}] Figures skipped (no match found): {total_skipped}")

if __name__ == "__main__":
    main()
