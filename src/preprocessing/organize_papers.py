"""
organize_papers.py

Organizes a dataset into per-paper folders containing:
- The original PDF
- The JSON file with caption/context chunks
- The metadata JSON (from pdffigures2.0)
- All extracted figure images

The script expects a consistent folder structure under a base path (e.g., 'output/chemistry').
It creates an organized version in a 'papers/' subfolder, one folder per paper.

Example structure per paper:
papers/
└── 10.1234_xyz123/
    ├── paper.pdf
    ├── chunks.json
    ├── metadata.json
    └── figures/
        ├── 10.1234_xyz123-fig1.png
        └── 10.1234_xyz123-fig2.png
"""

import os
import shutil
import argparse
from pathlib import Path

def organize_papers(base_path, pdf_dir="chem_bundle", chunks_dir="chunks", json_dir="json", figures_dir="figures", output_dir="papers"):
    base_path = Path(base_path)
    pdf_folder = base_path / pdf_dir
    chunks_folder = base_path / chunks_dir
    json_folder = base_path / json_dir
    figures_folder = base_path / figures_dir
    output_folder = base_path / output_dir

    output_folder.mkdir(parents=True, exist_ok=True)
    chunk_files = list(chunks_folder.glob("*.json"))
    log = []

    for chunk_file in chunk_files:
        pdf_id = chunk_file.stem.replace("_chunks", "")
        paper_dir = output_folder / pdf_id
        figures_out_dir = paper_dir / "figures"
        figures_out_dir.mkdir(parents=True, exist_ok=True)

        # copy PDF
        pdf_src = pdf_folder / f"{pdf_id}.pdf"
        pdf_dst = paper_dir / "paper.pdf"
        if pdf_src.exists():
            shutil.copy(pdf_src, pdf_dst)
        else:
            log.append(f"Missing PDF: {pdf_src}")

        # copy chunk JSON
        shutil.copy(chunk_file, paper_dir / "chunks.json")

        # copy metadata JSON
        metadata_src = json_folder / f"{pdf_id}.json"
        metadata_dst = paper_dir / "metadata.json"
        if metadata_src.exists():
            shutil.copy(metadata_src, metadata_dst)
        else:
            log.append(f"Missing metadata: {metadata_src}")

        # copy figure images
        matched_figs = list(figures_folder.glob(f"{pdf_id}-*.png"))
        if not matched_figs:
            log.append(f"No figures found for: {pdf_id}")
        for fig_file in matched_figs:
            shutil.copy(fig_file, figures_out_dir / fig_file.name)

    if log:
        print("\n=== WARNINGS ===")
        for entry in log:
            print(entry)
    else:
        print("All files organized successfully.")

def main():
    parser = argparse.ArgumentParser(description="Organize dataset into per-paper folders.")
    parser.add_argument("--base_path", required=True, help="Path to dataset root (e.g., output/chemistry)")
    parser.add_argument("--pdf_dir", default="chem_bundle", help="Subfolder with PDFs")
    parser.add_argument("--chunks_dir", default="chunks", help="Subfolder with chunk JSON files")
    parser.add_argument("--json_dir", default="json", help="Subfolder with metadata JSON files")
    parser.add_argument("--figures_dir", default="figures", help="Subfolder with figure images")
    parser.add_argument("--output_dir", default="papers", help="Output folder for organized papers")

    args = parser.parse_args()
    organize_papers(
        base_path=args.base_path,
        pdf_dir=args.pdf_dir,
        chunks_dir=args.chunks_dir,
        json_dir=args.json_dir,
        figures_dir=args.figures_dir,
        output_dir=args.output_dir
    )

if __name__ == "__main__":
    main()
