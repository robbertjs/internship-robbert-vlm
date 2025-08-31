"""
merge_queries_with_passages.py

Merge queries with their corresponding passages based on image_filename.

Overview
- Loads queries from a JSONL file, grouped by image_filename.
- Loads passages (text chunks with image references) from another JSONL file.
- For each passage with an image, attaches all queries linked to that image.
- Writes a new JSONL file where each record contains:
  * image_filename
  * text_description
  * query
  * (optional) image base64 if present in the passage

Inputs/Outputs:
- passages_path : JSONL with passages (must contain 'image_filename')
- queries_path  : JSONL with queries (must contain 'image_filename' + 'query')
- out_path      : JSONL with merged (query, passage) pairs
"""

import json
from collections import defaultdict
from tqdm import tqdm

# ==== CONFIG ====
passages_path = "converted_jsonl_pubmed/pubmed_passages_context.jsonl"
queries_path  = "converted_jsonl_pubmed/pubmed_queries.jsonl"
out_path      = "pubmed_merged/pubmed_merged_context.jsonl"

def _nonempty_line_count(path: str) -> int:
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n

# ==== LOAD QUERIES ====
q_by_img = defaultdict(list)
q_total = _nonempty_line_count(queries_path)
with open(queries_path, "r", encoding="utf-8") as f:
    for line in tqdm(f, total=q_total, desc="Loading queries"):
        if not line.strip():
            continue
        q = json.loads(line)
        img = q.get("image_filename")
        if img and q.get("query"):
            q_by_img[img].append(q["query"])

# ==== MERGE ====
pairs = 0
p_total = _nonempty_line_count(passages_path)
with open(passages_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
    for line in tqdm(fin, total=p_total, desc="Merging"):
        if not line.strip():
            continue
        doc = json.loads(line)
        img = doc.get("image_filename")
        if not img:
            continue
        queries = q_by_img.get(img, [])
        if not queries:
            continue
        base = {
            "image_filename": img,
            "text_description": doc.get("text_description", "")
        }
        if "image" in doc:
            base["image"] = doc["image"]
        for qtext in queries:
            rec = dict(base)
            rec["query"] = qtext
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            pairs += 1

print(f"Wrote {pairs} examples to {out_path}")
