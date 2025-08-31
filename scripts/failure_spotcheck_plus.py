"""
failure_spotcheck_plus.py

Sample failure cases from retrieval runs (richer features than the basic version).

What it scans
- Recursively finds pairs of:
  * *_query_metrics.json           (per-query metrics; expects P@k keys)
  * *_run_results_enriched.json    (retrieved items with scores/text)

Failure definitions
- not_in_topk : all P@j (j<=k) == 0  → strict/catastrophic failure
- top1_wrong  : P@1 == 0             → wrong at rank 1

Features per failure
- top-k doc ids and scores
- min-max normalized top-k scores (per query)
- margins: (score@1 - score@2), (score@1 - score@k)
- softmax entropy over top-k scores (uncertainty proxy)
- near_miss_bin: hit@1 / in_2_5 / in_6_10 / off_10 (from P@k)
- normalized top1 score across failures (for bucketing)

Outputs (per model)
- {model}__{fail_mode}__failure_spotcheck_examples.json : nested dict
  [domain][model__config][label] -> list of entries
- {model}__{fail_mode}__failure_spotcheck_examples.csv  : flattened rows
- (optional) per-config JSON/CSV (when --per-config-outputs)
- (optional) unsampled all-failures CSV with rich columns (when --write-all-failures)

CLI
--root                : folder to search (recursive)
--k                   : top-k cutoff for not_in_topk & near-miss bins (default 10)
--k_topk              : how many top results to capture & analyze (default 5)
--samples             : max samples per bucket per run (default 5)
--seed                : RNG seed
--fail-mode           : {not_in_topk, top1_wrong}
--per-config-outputs  : also emit per-config files
--write-all-failures  : write unsampled *_failure_all_examples__k{k_topk}.csv
"""

import argparse, json, re, glob, os, random, csv, math
from collections import defaultdict

# Parse filenames like:
#   chemistry_eval_colqwen2textimage_caption_q1_query_metrics.json
R_QUERY = re.compile(
    r'^(?P<domain>[^_]+)_eval_(?P<model>.+?)textimage_(?P<config>.+?)_q\d+_query_metrics\.json$'
)

# ---------- helpers ----------

def percentile(values, p):
    if not values: return None
    xs = sorted(values); idx = (len(xs)-1)*p
    lo, hi = int(idx), min(int(idx)+1, len(xs)-1)
    if lo == hi: return xs[lo]
    frac = idx - lo
    return xs[lo]*(1-frac) + xs[hi]*frac

def minmax_norm(xs):
    if not xs: return []
    lo, hi = min(xs), max(xs)
    if hi == lo: return [0.5]*len(xs)
    return [(x-lo)/(hi-lo) for x in xs]

def normalize_scores_across_failures(scores):
    # Kept for backward-compat bucket selection
    if not scores: return []
    lo, hi = min(scores), max(scores)
    if hi == lo: return [0.5]*len(scores)
    return [(s-lo)/(hi-lo) for s in scores]

def softmax(xs):
    if not xs: return []
    m = max(xs)
    exp = [math.exp(x-m) for x in xs]
    Z = sum(exp)
    return [e/Z for e in exp]

def is_failed_not_in_topk(qm, k=10):
    """Catastrophic failure: all P@j (j<=k) == 0."""
    p = []
    for key,val in qm.items():
        m = re.match(r'^P[_@](\d+)$', key)
        if m and int(m.group(1))<=k:
            p.append(float(val))
    return bool(p) and all(v==0.0 for v in p)

def is_failed_top1_wrong(qm, **_):
    """Wrong@1: P@1 == 0."""
    if "P_1" in qm: return float(qm["P_1"])==0.0
    if "P@1" in qm: return float(qm["P@1"])==0.0
    if "P"   in qm: return float(qm["P"])==0.0  # fallback if "P" means P@1
    return False

def near_miss_bin_from_metrics(qm, k_hi=10):
    """
    Near-miss bins from P@k (no RR required):
      - 'hit@1'   if P@1>0
      - 'in_2_5'  if P@5>0 and P@1==0
      - 'in_6_10' if P@10>0 and P@5==0
      - 'off_10'  if P@10==0
    """
    p1  = float(qm.get("P_1", qm.get("P@1", 0.0)))
    p5  = float(qm.get("P_5", qm.get("P@5", 0.0)))
    p10 = float(qm.get("P_10", qm.get("P@10", 0.0)))
    if p1>0:  return "hit@1"
    if p5>0:  return "in_2_5"
    if p10>0: return "in_6_10"
    return "off_10"

def parse_filename(fname):
    m = R_QUERY.match(os.path.basename(fname))
    return (m.group('domain'), m.group('model'), m.group('config')) if m else None

def topk_from_enriched(entry_dict, k=5):
    """Return up to top-k (doc_id, score, text)."""
    items = []
    for doc_id, info in entry_dict.items():
        score = float(info.get("score", float("-inf")))
        txt = info.get("text_description", "")
        items.append((doc_id, score, txt))
    items.sort(key=lambda t: t[1], reverse=True)
    return items[:k]

def find_enriched_for_metrics(metrics_path):
    cand = metrics_path.replace("_query_metrics.json","_run_results_enriched.json")
    if os.path.exists(cand): return cand
    d = os.path.dirname(metrics_path); base = os.path.basename(metrics_path)
    prefix = base.split("_query_metrics.json")[0]
    hits = glob.glob(os.path.join(d, prefix.replace("_query_metrics","")+"_run_results_enriched.json"))
    return hits[0] if hits else None

def collect_runs(root):
    runs = []
    for qf in glob.glob(os.path.join(root,"**","*_query_metrics.json"), recursive=True):
        meta = parse_filename(os.path.basename(qf))
        if not meta: continue
        domain, model, config = meta
        ef = find_enriched_for_metrics(qf)
        if not ef or not os.path.exists(ef):
            print(f"[WARN] Missing enriched for metrics file: {qf}")
            continue
        runs.append((domain, model, config, qf, ef))
    return runs

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Folder with *_query_metrics.json and *_run_results_enriched.json (recursive)")
    ap.add_argument("--k", type=int, default=10, help="Top-k cutoff for 'not_in_topk' and near-miss bins")
    ap.add_argument("--k_topk", type=int, default=5, help="How many top results to capture (margins/entropy/decay)")
    ap.add_argument("--samples", type=int, default=5, help="Max samples per bucket per run (for exemplars)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fail-mode", choices=["not_in_topk","top1_wrong"], default="not_in_topk")
    ap.add_argument("--per-config-outputs", action="store_true", help="Also write separate JSON/CSV per config")
    ap.add_argument("--write-all-failures", action="store_true", help="Write an unsampled all_failures CSV with all features")
    args = ap.parse_args()
    random.seed(args.seed)

    fail_pred = is_failed_not_in_topk if args.fail_mode=="not_in_topk" else is_failed_top1_wrong

    runs = collect_runs(args.root)
    if not runs:
        print("No runs found. Check --root.")
        return

    # group outputs by model to avoid overwrites
    combined_rows_by_model = defaultdict(list)

    # FOUR levels: model -> domain -> model_config -> label -> list
    combined_json_by_model = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )

    percfg_rows_by_model = defaultdict(lambda: defaultdict(list))

    # FIVE levels: model -> config -> domain -> model_config -> label -> list
    percfg_json_by_model = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(
                    lambda: defaultdict(list)
                )
            )
        )
    )

    all_fail_rows_by_model = defaultdict(list)

    for domain, model, config, qfile, efile in runs:
        with open(qfile,"r",encoding="utf-8") as f: qmetrics = json.load(f)
        with open(efile,"r",encoding="utf-8") as f: enriched = json.load(f)

        failures = []
        for query, qm in qmetrics.items():
            ent = enriched.get(query)
            if not ent: continue
            if not fail_pred(qm, k=args.k): continue

            topk = topk_from_enriched(ent, k=args.k_topk)
            if not topk: continue

            doc_ids  = [d for (d,s,t) in topk]
            scores_r = [float(s) for (d,s,t) in topk]
            texts    = [t for (d,s,t) in topk]
            s1 = scores_r[0] if scores_r else None
            s2 = scores_r[1] if len(scores_r)>1 else None
            sl = scores_r[-1] if scores_r else None

            # per-query normalization (robust)
            scores_norm_topk = minmax_norm(scores_r)

            # confidence features
            margin_12_raw = (s1 - s2) if (s1 is not None and s2 is not None) else None
            margin_1k_raw = (s1 - sl) if (s1 is not None and sl is not None) else None
            probs = softmax(scores_r)
            entropy = -sum(p*math.log(p+1e-12) for p in probs) if probs else None

            nm_bin = near_miss_bin_from_metrics(qm, k_hi=args.k)

            failures.append({
                "query": query,
                "topk_doc_ids": doc_ids,
                "topk_scores_raw": scores_r,
                "topk_scores_norm_topk": scores_norm_topk,
                "top1_doc_id": doc_ids[0],
                "top1_score_raw": s1,
                "top2_score_raw": s2,
                "margin_12_raw": margin_12_raw,
                "margin_1k_raw": margin_1k_raw,
                "entropy": entropy,
                "top1_text_description": texts[0] if texts else "",
                "near_miss_bin": nm_bin,
            })

        if not failures: continue

        # across-failure normalization (for buckets)
        cross_norm = normalize_scores_across_failures([c["top1_score_raw"] for c in failures])
        for c, ns in zip(failures, cross_norm):
            c["top1_score_normalized"] = ns

        ns = [c["top1_score_normalized"] for c in failures]
        p25, p75 = percentile(ns, 0.25), percentile(ns, 0.75)
        print(f"[{domain} | {model} | {config}] failures={len(ns)}  P25={p25:.2f}  P75={p75:.2f}")

        confident = [c for c in failures if c["top1_score_normalized"] >= p75]
        uncertain = [c for c in failures if c["top1_score_normalized"] <= p25]
        conf_qs = set(c["query"] for c in confident)
        uncertain = [c for c in uncertain if c["query"] not in conf_qs]
        random.shuffle(confident); random.shuffle(uncertain)
        confident = confident[:args.samples]; uncertain = uncertain[:args.samples]
        model_config = f"{model}__{config}"

        # spotcheck (sampled) outputs
        for label, bucket in (("confidently_wrong", confident), ("not_confident_wrong", uncertain)):
            for c in bucket:
                entry = {
                    "query": c["query"],
                    "top1_doc_id": c["top1_doc_id"],
                    "top1_score_raw": c["top1_score_raw"],
                    "top1_score_normalized": c["top1_score_normalized"],
                    "top1_text_description": c["top1_text_description"],
                    "top2_score_raw": c["top2_score_raw"],
                    "margin_12_raw": c["margin_12_raw"],
                    "margin_1k_raw": c["margin_1k_raw"],
                    "entropy": c["entropy"],
                    "near_miss_bin": c["near_miss_bin"],
                }
                # per-model combined
                combined_json_by_model[model][domain][model_config][label].append(entry)
                combined_rows_by_model[model].append({
                    "domain": domain, "model": model, "configuration": config,
                    "bucket": label, **entry
                })
                # per-config (nested by model -> config)
                percfg_json_by_model[model][config][domain][model_config][label].append(entry)
                percfg_rows_by_model[model][config].append({
                    "domain": domain, "model": model, "configuration": config,
                    "bucket": label, **entry
                })

        # unsampled all-failures (for clean aggregates)
        for c in failures:
            all_fail_rows_by_model[model].append({
                "domain": domain, "model": model, "configuration": config,
                "query": c["query"],
                "top1_doc_id": c["top1_doc_id"],
                "top1_score_raw": c["top1_score_raw"],
                "top1_score_normalized": c["top1_score_normalized"],
                "top2_score_raw": c["top2_score_raw"],
                "margin_12_raw": c["margin_12_raw"],
                "margin_1k_raw": c["margin_1k_raw"],
                "entropy": c["entropy"],
                "near_miss_bin": c["near_miss_bin"],
                "topk_doc_ids_json": json.dumps(c["topk_doc_ids"], ensure_ascii=False),
                "topk_scores_raw_json": json.dumps(c["topk_scores_raw"]),
                "topk_scores_norm_topk_json": json.dumps(c["topk_scores_norm_topk"]),
            })

    # ---------- write per-model outputs ----------
    for model in combined_rows_by_model.keys():
        safe_model = re.sub(r'[^A-Za-z0-9_.+-]+', '-', model.strip())
        base = os.path.join(args.root, f"{safe_model}__{args.fail_mode}")

        # spotcheck (combined)
        json_path = f"{base}__failure_spotcheck_examples.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(combined_json_by_model[model], f, ensure_ascii=False, indent=2)

        csv_path = f"{base}__failure_spotcheck_examples.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "domain","model","configuration","bucket","query","top1_doc_id",
                "top1_score_raw","top1_score_normalized","top2_score_raw",
                "margin_12_raw","margin_1k_raw","entropy","near_miss_bin",
                "top1_text_description"
            ]
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(combined_rows_by_model[model])
        print(f"Wrote: {json_path}\nWrote: {csv_path}")

        # per-config spotcheck
        if args.per_config_outputs:
            for cfg, rows in percfg_rows_by_model[model].items():
                safe_cfg = re.sub(r'[^A-Za-z0-9_.+-]+', '-', cfg.strip())
                jpath = f"{base}__{safe_cfg}__failure_spotcheck_examples.json"
                cpath = f"{base}__{safe_cfg}__failure_spotcheck_examples.csv"
                with open(jpath, "w", encoding="utf-8") as f:
                    json.dump(percfg_json_by_model[model][cfg], f, ensure_ascii=False, indent=2)
                with open(cpath, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(rows)
                print(f"Wrote: {jpath}\nWrote: {cpath}")

        # unsampled all-failures (best for aggregates)
        if args.write_all_failures and all_fail_rows_by_model[model]:
            all_csv = f"{base}__failure_all_examples__k{args.k_topk}.csv"
            with open(all_csv, "w", newline="", encoding="utf-8") as f:
                fieldnames = [
                    "domain","model","configuration","query","top1_doc_id",
                    "top1_score_raw","top1_score_normalized","top2_score_raw",
                    "margin_12_raw","margin_1k_raw","entropy","near_miss_bin",
                    "topk_doc_ids_json","topk_scores_raw_json","topk_scores_norm_topk_json"
                ]
                    # ^^ used by failure_viz.py for decay/heatmaps, etc.
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(all_fail_rows_by_model[model])
            print(f"Wrote: {all_csv}")

    print("Done.")

if __name__ == "__main__":
    main()
