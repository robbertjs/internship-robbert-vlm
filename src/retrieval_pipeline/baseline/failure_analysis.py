import json
import random
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

def load_jsonl(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

# load data
query_metadata = load_jsonl("chemistry_query_metadata.jsonl")
retrieval_results = load_jsonl("chemistry_top10.jsonl")

# convert chunk list to a dict with text previews
with open("chemistry_chunk_metadata.jsonl", encoding="utf-8") as f:
    chunk_metadata = {
        json.loads(line)["chunk_id"]: json.loads(line)["text"][:300].replace("\n", " ")
        for line in f
    }

failures = []
ranks = []
domains = []
fail_query_indices = []

for result in tqdm(retrieval_results):
    query_index = result["query_index"]
    retrieved_chunks = result["retrieved_chunks"]
    query_info = query_metadata[query_index]
    gt_chunk_id = query_info["chunk_id"]
    query_text = query_info["question"]
    domain = query_info.get("domain", "chemistry")

    # check if GT chunk was retrieved
    if gt_chunk_id not in retrieved_chunks:
        # add to failures
        failures.append({
            "query_index": query_index,
            "query": query_text,
            "ground_truth_chunk_id": gt_chunk_id,
            "top_k_retrieved": retrieved_chunks,
            "top1_chunk_preview": chunk_metadata.get(retrieved_chunks[0], "Not found"),
            "domain": domain
        })
        fail_query_indices.append(query_index)
    else:
        # GT was retrieved: store its rank
        rank = retrieved_chunks.index(gt_chunk_id) + 1
        ranks.append(rank)
        domains.append(domain)


# JSONL with full failure info
with open("failures.jsonl", "w", encoding="utf-8") as f:
    for entry in failures:
        f.write(json.dumps(entry) + "\n")

# CSV table summary
pd.DataFrame(failures).to_csv("failures_summary.csv", index=False)

# CSV rank distribution for correctly retrieved
pd.DataFrame({
    "query_index": [i for i in range(len(retrieval_results)) if i not in fail_query_indices],
    "rank": ranks,
    "domain": domains
}).to_csv("rank_distribution.csv", index=False)

# plot histogram
plt.hist(ranks, bins=range(1, 12), align='left', rwidth=0.8)
plt.title("Ground Truth Rank Distribution (Correct Retrievals)")
plt.xlabel("Rank Position")
plt.ylabel("Number of Queries")
plt.xticks(range(1, 11))
plt.grid(axis='y')
plt.tight_layout()
plt.show()
