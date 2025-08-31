import json
import numpy as np
from tqdm import tqdm

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def evaluate_retrieval(results, query_metadata, k_values=[1, 5, 10]):
    gt_lookup = {i: item["chunk_id"] for i, item in enumerate(query_metadata)}

    mrr_scores = []
    recall_scores = {k: [] for k in k_values}
    precision_scores = {k: [] for k in k_values}
    hits_at_k = {k: 0 for k in k_values}
    ndcg_scores = {k: [] for k in k_values}

    for result in results:
        idx = int(result["query_index"])
        predicted = result["retrieved_chunks"]
        ground_truth = gt_lookup[idx]

        # MRR
        try:
            rank = predicted.index(ground_truth) + 1
            mrr_scores.append(1 / rank)
        except ValueError:
            mrr_scores.append(0.0)

        for k in k_values:
            top_k = predicted[:k]
            hit = ground_truth in top_k
            hits_at_k[k] += int(hit)
            recall_scores[k].append(1.0 if hit else 0.0)
            precision_scores[k].append(1.0 / k if hit else 0.0)

            if hit:
                rank = top_k.index(ground_truth) + 1
                ndcg = 1 / np.log2(rank + 1)
            else:
                ndcg = 0.0
            ndcg_scores[k].append(ndcg)

    total = len(results)
    scores = {
        "MRR": np.mean(mrr_scores),
    }
    for k in k_values:
        scores[f"Recall@{k}"] = np.mean(recall_scores[k])
        scores[f"Precision@{k}"] = np.mean(precision_scores[k])
        scores[f"Hits@{k}"] = hits_at_k[k] / total
        scores[f"NDCG@{k}"] = np.mean(ndcg_scores[k])

    return scores

def main():
    print("loading local files...")
    results = load_jsonl("chemistry_top10.jsonl")
    query_metadata = load_jsonl("chemistry_query_metadata.jsonl")

    print("evaluating...")
    scores = evaluate_retrieval(results, query_metadata)

    print("=== Evaluation Results ===")
    for k, v in scores.items():
        print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()
