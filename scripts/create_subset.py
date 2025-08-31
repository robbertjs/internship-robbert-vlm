"""
create_subset.py

Utility script to create smaller subsets of JSONL data for quick testing.

What it does
- Takes the first N entries (e.g., 100, 1000) from each JSONL input file.
- Writes them to a parallel output folder named "<input_dir>_subset".
- Useful for debugging pipelines or running lightweight tests.

Configuration
- domain       : "pubmed" or "chemistry"
- input_dir    : converted_jsonl_<domain>
- output_dir   : <input_dir>_subset
- subset_sizes : list of sizes to export (default: [100, 1000])
- input_files  : list of expected JSONL filenames
"""

import os
import json

# Configuration
domain = "pubmed"  # or "chemistry"
input_dir = f"converted_jsonl_{domain}"
output_dir = f"{input_dir}_subset"
os.makedirs(output_dir, exist_ok=True)

subset_sizes = [100, 1000]
input_files = [
    f"{domain}_passages_caption.jsonl",
    f"{domain}_passages_context.jsonl",
    f"{domain}_passages_caption_context.jsonl",
    f"{domain}_passages_caption_noimg.jsonl",
    f"{domain}_passages_caption_context_noimg.jsonl",
    f"{domain}_queries.jsonl"
]

def load_jsonl(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def save_jsonl(filepath, entries):
    with open(filepath, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")
    print(f"[INFO] Saved {len(entries)} entries to {filepath}")

def create_subsets():
    for filename in input_files:
        full_path = os.path.join(input_dir, filename)
        if not os.path.exists(full_path):
            print(f"[WARNING] Skipping missing file: {full_path}")
            continue

        data = load_jsonl(full_path)
        for size in subset_sizes:
            subset = data[:size]
            out_filename = filename.replace(".jsonl", f"_{size}.jsonl")
            out_path = os.path.join(output_dir, out_filename)
            save_jsonl(out_path, subset)

if __name__ == "__main__":
    create_subsets()
