import json
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tqdm import tqdm
from colpali_wrapper import ColPaliWrapper
from utils.metrics import compute_metrics
from utils.data_loader import load_dataset

TOP_K = 5
RESULTS_FILE = "results_colpali.json"
FAILURES_FILE = "failures_colpali.json"

def evaluate_colpali():
    model = ColPaliWrapper()
    queries, chunks = load_dataset()
    print(f"Loaded {len(queries)} queries and {len(chunks)} figure chunks.")

    if len(queries) == 0 or len(chunks) == 0:
        print("[WARN] No queries or chunks loaded. Exiting...")
        return

    print("Encoding all chunks...")
    all_chunk_embeddings = model.encode_chunks(chunks)

    results, failures = [], []

    print("Evaluating retrieval...")
    for q in tqdm(queries):
        query_text = q["query"]
        ground_truth = q["ground_truth"]

        query_emb = model.encode_queries([query_text])
        # Ensure both embeddings are on the same device
        query_emb = query_emb.to(model.device)
        all_chunk_embeddings = all_chunk_embeddings.to(model.device)

        scores = model.processor.score_retrieval(query_emb, all_chunk_embeddings)
        scores = scores.squeeze(0).tolist()

        ranked_indices = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
        top_k = ranked_indices[:TOP_K]
        top_k_ids = [chunks[i]["id"] for i in top_k]

        try:
            rank = ranked_indices.index(next(i for i, c in enumerate(chunks) if c["id"] == ground_truth)) + 1
        except StopIteration:
            rank = None

        result = {"query": query_text, "ground_truth": ground_truth, "rank": rank, "top_k": top_k_ids}
        results.append(result)
        if rank is None or rank > TOP_K:
            failures.append(result)

    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    with open(FAILURES_FILE, "w") as f:
        json.dump(failures, f, indent=2)

    metrics = compute_metrics(results, top_k=TOP_K)
    print("Evaluation Metrics:", metrics)

if __name__ == "__main__":
    evaluate_colpali()
