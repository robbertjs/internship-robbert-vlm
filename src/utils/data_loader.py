import json
import os
import re

MAX_CONTEXT_LEN = 512  # Limit context length to avoid model errors

def load_dataset(
    base_dir="D:/Elsevier/test_dataset",
    chemistry_folder="Chemistry_papers_organized/papers",
    chemistry_qa="Chemistry_QA_output",
    pubmed_folder="Pubmed_papers_organized/papers",
    pubmed_qa="Pubmed_QA_output",
):
    """
    Load queries and chunks from the chemistry and pubmed datasets.
    - Queries: from QA JSON files if available.
    - Chunks: always from chunks.json (with figure images).
    Handles missing or empty files if that is the case.
    """

    all_queries = []
    all_chunks = []

    def process_domain(papers_dir, qa_dir, qa_filename):
        if not os.path.exists(papers_dir):
            print(f"[WARN] Missing directory: {papers_dir}, skipping...")
            return
        for paper_id in os.listdir(papers_dir):
            paper_path = os.path.join(papers_dir, paper_id)
            if not os.path.isdir(paper_path):
                continue

            figures_dir = os.path.join(paper_path, "figures")
            chunks_file = os.path.join(paper_path, "chunks.json")

            if not os.path.exists(chunks_file):
                print(f"[WARN] Missing chunks.json for {paper_id}, skipping...")
                continue

            # Load chunks
            with open(chunks_file, "r", encoding="utf-8") as f:
                try:
                    chunks_data = json.load(f)
                except json.JSONDecodeError:
                    print(f"[WARN] Invalid chunks.json in {paper_id}, skipping...")
                    continue

            raw_chunks = chunks_data.get("chunks", [])
            for c in raw_chunks:
                chunk_id = c.get("chunk_id")
                caption = c.get("caption", "")
                context = c.get("context", "")

                if len(context) > MAX_CONTEXT_LEN:
                    context = context[:MAX_CONTEXT_LEN] + "..."

                match = re.search(r"(figure|table)_(\d+)", chunk_id, re.IGNORECASE)
                if not match:
                    continue
                num = match.group(2)
                figure_pattern = f"{paper_id}-Figure{num}-"
                table_pattern = f"{paper_id}-Table{num}-"

                image_file = None
                if os.path.isdir(figures_dir):
                    for f_name in os.listdir(figures_dir):
                        if figure_pattern in f_name or table_pattern in f_name:
                            image_file = os.path.join(figures_dir, f_name)
                            break

                if image_file is None:
                    print(f"[WARN] No image found for {chunk_id} in {paper_id}, skipping chunk...")
                    continue

                all_chunks.append({
                    "id": f"{paper_id}_{chunk_id}",
                    "caption": caption,
                    "context": context,
                    "image_path": image_file,
                })

            # Load QA queries if available
            qa_file = os.path.join(qa_dir, paper_id, qa_filename)
            if os.path.exists(qa_file):
                try:
                    with open(qa_file, "r", encoding="utf-8") as f:
                        qa_data = json.load(f)
                        if isinstance(qa_data, list):
                            for qa in qa_data:
                                all_queries.append({
                                    "pdf_id": paper_id,
                                    "query": qa.get("question", ""),
                                    "ground_truth": f"{paper_id}_{qa.get('chunk_id')}",
                                })
                except json.JSONDecodeError:
                    print(f"[WARN] Invalid QA JSON in {paper_id}, skipping QA...")

    process_domain(
        os.path.join(base_dir, chemistry_folder),
        os.path.join(base_dir, chemistry_qa),
        "qa_chemistry.json"
    )
    process_domain(
        os.path.join(base_dir, pubmed_folder),
        os.path.join(base_dir, pubmed_qa),
        "qa_biology.json"
    )

    return all_queries, all_chunks


if __name__ == "__main__":
    queries, chunks = load_dataset()
    print(f"Loaded {len(queries)} queries and {len(chunks)} chunks.")
