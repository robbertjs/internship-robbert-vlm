"""
build_hf_dataset_report.py

Package papers into a Hugging Face–style dataset structure and emit a validation report.

Inputs (by domain)
- <domain>_papers_organized/papers/<pdf_id>/
    - chunks.json       : {"chunks": [{"chunk_id", "caption", "context", ...}, ...]}
    - metadata.json     : [{"name": "<fig_id>", "figType", "page", "renderURL", ...}, ...]
    - figures/          : rendered images referenced by metadata.renderURL
- <domain>_QA_output/new/<pdf_id>/qa_<domain>.json
    - [{"question": "...", "chunk_id": "figure_..."}, ...]

Outputs
- <domain>/<pdf_id>/figures/  (copied images)
- <domain>/<pdf_id>/data.json :
    {
      "pdf_id": "<pdf_id>",
      "documents": [
         {"chunk_id","caption","context","figType","page","image_path"}
      ],
      "queries": [{"question","chunk_id"}]
    }
- validation_report_<domain>.csv with per-paper counts and warnings.

Notes
- Validates that QA chunk_ids exist in documents and that referenced images are present.
- Prints a concise summary at the end.
"""

import os
import json
import csv
from glob import glob
from shutil import copy2
from tqdm import tqdm

def load_json(path):
    """Load a JSON file with UTF-8 fallback to Latin-1 if needed."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except UnicodeDecodeError:
        with open(path, "r", encoding="latin-1") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format in {path}: {e}")

def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def save_csv(path, rows, header):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def build_hf_dataset(domain):
    input_papers_dir = os.path.join(f"{domain}_papers_organized", "papers")
    input_qa_dir = os.path.join(f"{domain}_QA_output", "new")
    output_domain_dir = domain

    if not os.path.exists(input_papers_dir):
        raise FileNotFoundError(f"Folder '{input_papers_dir}' not found.")
    if not os.path.exists(input_qa_dir):
        raise FileNotFoundError(f"QA folder '{input_qa_dir}' not found.")

    os.makedirs(output_domain_dir, exist_ok=True)

    # Load QA files
    qa_by_pdf = {}
    missing_qa_count = 0
    print(f"Loading QA files from {input_qa_dir}...")
    for paper_folder in tqdm(glob(os.path.join(input_qa_dir, "*")), desc="QA Loading", unit="paper"):
        if not os.path.isdir(paper_folder):
            continue
        pdf_id = os.path.basename(paper_folder)
        qa_file = os.path.join(paper_folder, f"qa_{domain}.json")
        if os.path.exists(qa_file):
            try:
                qa_pairs = load_json(qa_file)
                qa_by_pdf[pdf_id] = [
                    {"question": qa["question"], "chunk_id": qa["chunk_id"]}
                    for qa in qa_pairs
                ]
            except Exception as e:
                print(f"[ERROR] Could not load QA file for {pdf_id}: {e}")
        else:
            missing_qa_count += 1
            print(f"[WARNING] No QA file found for {pdf_id}")

    all_warnings = []
    processed_papers = 0
    total_missing_images = 0
    skipped_papers = 0
    report_rows = []

    paper_folders = [p for p in glob(os.path.join(input_papers_dir, "*")) if os.path.isdir(p)]

    print(f"\nProcessing {len(paper_folders)} papers for {domain}...\n")
    for paper_folder in tqdm(paper_folders, desc=f"Building {domain} dataset", unit="paper"):
        pdf_id = os.path.basename(paper_folder)
        chunks_path = os.path.join(paper_folder, "chunks.json")
        metadata_path = os.path.join(paper_folder, "metadata.json")
        figures_dir = os.path.join(paper_folder, "figures")
        paper_warnings = []

        try:
            if not (os.path.exists(chunks_path) and os.path.exists(metadata_path)):
                warning = f"Skipping {pdf_id}: Missing chunks.json or metadata.json."
                all_warnings.append(warning)
                paper_warnings.append(warning)
                skipped_papers += 1
                report_rows.append([pdf_id, 0, 0, 0, "; ".join(paper_warnings)])
                continue

            chunks_data = load_json(chunks_path).get("chunks", [])
            metadata_data = load_json(metadata_path)
            metadata_by_name = {m["name"]: m for m in metadata_data}

            # Output paper folder
            output_paper_dir = os.path.join(output_domain_dir, pdf_id)
            os.makedirs(output_paper_dir, exist_ok=True)

            # Copy figures
            output_figures_dir = os.path.join(output_paper_dir, "figures")
            os.makedirs(output_figures_dir, exist_ok=True)
            missing_images_count = 0
            if os.path.exists(figures_dir):
                for fig_file in glob(os.path.join(figures_dir, "*")):
                    copy2(fig_file, output_figures_dir)

            # Build documents
            documents = []
            for chunk in chunks_data:
                fig_id = chunk["chunk_id"].replace("figure_", "").replace("table_", "")
                meta = metadata_by_name.get(fig_id, {})

                image_path = ""
                if meta.get("renderURL"):
                    image_filename = os.path.basename(meta["renderURL"])
                    image_path = f"figures/{image_filename}"
                    full_img_path = os.path.join(output_paper_dir, image_path)
                    if not os.path.exists(full_img_path):
                        warning = f"[{pdf_id}] Missing image: {image_path}"
                        all_warnings.append(warning)
                        paper_warnings.append(warning)
                        total_missing_images += 1
                        missing_images_count += 1

                documents.append({
                    "chunk_id": chunk["chunk_id"],
                    "caption": chunk.get("caption", ""),
                    "context": chunk.get("context", ""),
                    "figType": meta.get("figType", ""),
                    "page": meta.get("page", None),
                    "image_path": image_path
                })

            # Validate QA pairs
            chunk_ids = {d["chunk_id"] for d in documents}
            queries = []
            if pdf_id in qa_by_pdf and qa_by_pdf[pdf_id]:
                for qa in qa_by_pdf[pdf_id]:
                    if qa["chunk_id"] not in chunk_ids:
                        warning = f"[{pdf_id}] QA chunk_id '{qa['chunk_id']}' not found in documents."
                        all_warnings.append(warning)
                        paper_warnings.append(warning)
                    else:
                        queries.append(qa)
            else:
                warning = f"[{pdf_id}] No QA pairs found."
                all_warnings.append(warning)
                paper_warnings.append(warning)

            # Save data.json
            data_json = {
                "pdf_id": pdf_id,
                "documents": documents,
                "queries": queries
            }
            save_json(os.path.join(output_paper_dir, "data.json"), data_json)
            processed_papers += 1

            report_rows.append([pdf_id, len(documents), len(queries), missing_images_count, "; ".join(paper_warnings)])
        except Exception as e:
            skipped_papers += 1
            all_warnings.append(f"[{pdf_id}] Skipped due to error: {e}")

    # Save CSV report
    csv_path = f"validation_report_{domain}.csv"
    save_csv(csv_path, report_rows, ["pdf_id", "#documents", "#queries", "#missing_images", "warnings"])

    # Final summary
    print(f"\n=== SUMMARY for {domain.upper()} ===")
    print(f"Processed papers: {processed_papers}")
    print(f"Skipped papers: {skipped_papers}")
    print(f"Missing QA files: {missing_qa_count}")
    print(f"Missing images: {total_missing_images}")
    print(f"Validation report saved to {csv_path}")
    print(f"Output folder: {output_domain_dir}/")

if __name__ == "__main__":
    build_hf_dataset("chemistry")
    # build_hf_dataset("pubmed")
