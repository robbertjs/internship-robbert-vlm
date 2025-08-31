"""
bm25_python.py

BM25 baseline retrieval and evaluation.

What it does
- Loads a corpus (JSONL) of documents (id + text) and queries (TSV).
- Runs BM25Okapi (rank_bm25) with k1=0.9, b=0.4 (default).
- Retrieves top-k documents per query (default: 10).
- Writes results in TREC run format under runs/.
- Evaluates against qrels (trec-style relevance judgments).
- Prints P@k, MRR@k, and nDCG@k metrics for both Chemistry and PubMed datasets.

Inputs
- Corpus JSONL (with fields: id/image_filename, contents/text_description)
- Queries TSV  (format: "<qid>\t<query>")
- Qrels TXT    (trec-style: qid 0 docid rel)

Outputs
- TREC run file under runs/ (per domain).
- Printed evaluation metrics to stdout.

Usage
python bm25_python.py --hits 10
"""

import json, regex as re, math, argparse
from rank_bm25 import BM25Okapi
from collections import defaultdict
from tqdm import tqdm
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

# Simple tokenizer (letters + digits)
TOKENIZER = re.compile(r"\p{L}+\p{M}*|\d+")

def tok(s):
    return TOKENIZER.findall((s or "").lower())

def load_corpus(jsonl_path):
    docids, docs = [], []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            # anserini-style first; fallback to originals
            docid = ex.get("id") or ex.get("image_filename")
            text  = ex.get("contents") or ex.get("text_description") or ""
            tokens = tok(text)
            if docid and tokens:
                docids.append(docid)
                docs.append(tokens)
    if not docs:
        raise ValueError(f"No non-empty docs found in {jsonl_path}. Check field names.")
    return docids, docs

def load_queries_tsv(tsv_path):
    q = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            qid, text = line.rstrip("\n").split("\t", 1)
            q.append((qid, tok(text)))
    return q

def write_trec(run_path, results):
    with open(run_path, "w", encoding="utf-8") as out:
        for qid, ranked in results.items():
            for rank, (docid, score) in enumerate(ranked, start=1):
                out.write(f"{qid} Q0 {docid} {rank} {score:.4f} bm25_py\n")

# --- metrics ---
def load_qrels(path):
    qrels = defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            qid, _, docid, rel = line.strip().split()
            if int(rel) > 0:
                qrels[qid].add(docid)
    return qrels

def prec_at_k(ranked, rels, k):
    return sum(1 for d in ranked[:k] if d in rels)/k if ranked else 0.0

def mrr_at_k(ranked, rels, k):
    for i, d in enumerate(ranked[:k], start=1):
        if d in rels: return 1.0/i
    return 0.0

def ndcg_at_k(ranked, rels, k):
    dcg = 0.0
    for i, d in enumerate(ranked[:k], start=1):
        if d in rels: dcg += 1.0/math.log2(i+1)
    R = min(len(rels), k)
    idcg = sum(1.0/math.log2(i+1) for i in range(1, R+1)) if R>0 else 0.0
    return (dcg/idcg) if idcg>0 else 0.0

def evaluate(qrels_path, run_dict, ks=(1,3,5,10)):
    qrels = load_qrels(qrels_path)
    agg = {f"P@{k}":0 for k in ks} | {f"MRR@{k}":0 for k in ks} | {f"nDCG@{k}":0 for k in ks}
    Q = len(qrels) or 1
    for qid, rels in qrels.items():
        ranked = [d for d,_ in run_dict.get(qid, [])]
        for k in ks:
            agg[f"P@{k}"]    += prec_at_k(ranked, rels, k)
            agg[f"MRR@{k}"]  += mrr_at_k(ranked, rels, k)
            agg[f"nDCG@{k}"] += ndcg_at_k(ranked, rels, k)
    return {m: v/Q for m,v in agg.items()}

def _score_one(bm25, docids, hits, item):
    qid, qtok = item
    scores = np.asarray(bm25.get_scores(qtok), dtype=np.float32)
    if scores.size == 0:
        return qid, []
    k = min(hits, scores.size)
    idxs = np.argpartition(scores, -k)[-k:]
    idxs = idxs[np.argsort(scores[idxs])[::-1]]
    ranked = [(docids[i], float(scores[i])) for i in idxs]
    return qid, ranked

def search_and_eval(corpus_jsonl, queries_tsv, qrels_txt, run_out, k1=0.9, b=0.4, hits=10, workers=None):
    # Load corpus
    docids, tokenized_docs = load_corpus(corpus_jsonl)
    bm25 = BM25Okapi(tokenized_docs, k1=k1, b=b)

    # Load queries
    queries = load_queries_tsv(queries_tsv)

    # Pick a sensible number of workers (avoid oversubscription)
    if workers is None:
        workers = min(4, max(1, os.cpu_count() // 2))

    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_score_one, bm25, docids, hits, item) for item in queries]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"BM25 Search (workers={workers}): {corpus_jsonl}"):
            qid, ranked = fut.result()
            results[qid] = ranked

    # Write TREC run
    write_trec(run_out, results)

    # Evaluate
    metrics = evaluate(qrels_txt, results)
    return metrics

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chem_corpus", default="anserini_corpus/chemistry_caption_context.jsonl")
    ap.add_argument("--chem_queries", default="runs_meta/chemistry_caption_context.queries.tsv")
    ap.add_argument("--chem_qrels", default="runs_meta/chemistry_caption_context.qrels.txt")
    ap.add_argument("--pub_corpus", default="anserini_corpus/pubmed_caption_context.jsonl")
    ap.add_argument("--pub_queries", default="runs_meta/pubmed_caption_context.queries.tsv")
    ap.add_argument("--pub_qrels", default="runs_meta/pubmed_caption_context.qrels.txt")
    ap.add_argument("--hits", type=int, default=10)  # retrieve top-10 only
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    print("=== BM25 (Python) — Chemistry (Caption+Context) ===")
    chem = search_and_eval(args.chem_corpus, args.chem_queries, args.chem_qrels,
                           "runs/chemistry_caption_context.bm25_py.txt",
                           k1=0.9, b=0.4, hits=args.hits)
    for k in ["P@1","P@3","P@5","P@10","MRR@1","MRR@3","MRR@5","MRR@10","nDCG@1","nDCG@3","nDCG@5","nDCG@10"]:
        print(f"{k}: {chem.get(k,0):.4f}")

    print("\n=== BM25 (Python) — PubMed (Caption+Context) ===")
    pub = search_and_eval(args.pub_corpus, args.pub_queries, args.pub_qrels,
                          "runs/pubmed_caption_context.bm25_py.txt",
                          k1=0.9, b=0.4, hits=args.hits)
    for k in ["P@1","P@3","P@5","P@10","MRR@1","MRR@3","MRR@5","MRR@10","nDCG@1","nDCG@3","nDCG@5","nDCG@10"]:
        print(f"{k}: {pub.get(k,0):.4f}")
