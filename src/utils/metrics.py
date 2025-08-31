def compute_metrics(results, top_k=10):
    """
    Compute MRR, Precision@k, and NDCG@k.
    """
    import math

    def dcg(rank):
        return 1 / math.log2(rank + 1)

    mrr = 0
    precision_at_k = 0
    ndcg = 0
    valid_results = 0

    for r in results:
        if r["rank"] is not None:
            valid_results += 1
            mrr += 1 / r["rank"]
            if r["rank"] <= top_k:
                precision_at_k += 1
                ndcg += dcg(r["rank"])

    if valid_results == 0:
        return {"MRR": 0, f"P@{top_k}": 0, f"NDCG@{top_k}": 0}

    mrr /= valid_results
    precision_at_k /= valid_results
    ndcg /= valid_results
    return {"MRR": round(mrr, 4), f"P@{top_k}": round(precision_at_k, 4), f"NDCG@{top_k}": round(ndcg, 4)}
