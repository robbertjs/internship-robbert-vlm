"""
taxonomy.py

Prepares a CSV for error-taxonomy labeling by merging retrieval failure cases
with ground-truth (GT) queries.

Overview
- Load GT JSONL for two domains (biomedical, chemistry) with required fields:
  'query', 'text_description', 'image_filename'.
- Normalize queries and de-duplicate GT per (domain, normalized query) by
  keeping the longest caption. Write an audit CSV for collisions.
- Load one or more failure CSVs (must include 'domain' and 'query'), standardize
  retrieved-field names, and attach the GT match via normalized query.
- Write:
  * a combined annotation CSV,
  * per-model CSVs,
  * an optional domain-balanced sample for quick manual labeling.
- Optionally, after manual labeling (column 'error_type'), plot error-type
  frequencies to a PNG.

CLI arguments (see argparse in main):
--pubmed_jsonl / --chemistry_jsonl : GT JSONL paths
--fail_csv                         : one or more failure CSVs
--out_combined                     : merged CSV for annotation
--out_per_model_dir                : directory with per-model splits
--out_sample                       : small balanced sample CSV
--sample_per_domain                : rows per domain for the sample (0 disables)
--plot_from / --plot_out           : labeled CSV → histogram PNG
"""

import json
import re
import argparse
from pathlib import Path
import csv  # for csv quoting constants

import pandas as pd
import matplotlib.pyplot as plt


def safe_to_csv(df: pd.DataFrame, path: Path):
    """Write CSV robustly (handles quotes/newlines)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
        escapechar="\\",
    )


def normalize_query(q: str) -> str:
    """Light normalization to stabilize joins."""
    q = (q or "").strip()
    q = re.sub(r"\s+", " ", q)
    # Optional: strip trivial trailing punctuation
    q = re.sub(r"[ \t\r\n]*[.;,:-]+$", "", q)
    return q


def load_gt_jsonl(path: Path, domain_label: str) -> pd.DataFrame:
    """Load ground-truth JSONL with query, text_description, image_filename."""
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["domain"] = domain_label
            rows.append(obj)
    df = pd.DataFrame(rows)
    expected = {"query", "text_description", "image_filename"}
    missing = expected - set(df.columns)
    if missing:
        raise RuntimeError(
            f"{path} is missing required fields {missing}. "
            "Expected: 'query', 'text_description', 'image_filename'."
        )
    df = df.rename(
        columns={
            "text_description": "gt_text_description",
            "image_filename": "gt_image_filename",
        }
    )
    df["query_norm"] = df["query"].map(normalize_query)
    return df


def load_failures_csv(paths) -> pd.DataFrame:
    """Concat multiple failure CSVs with uniform schema."""
    dfs = []
    for p in paths:
        df = pd.read_csv(p, encoding="utf-8")
        df["source_csv"] = Path(p).name
        dfs.append(df)
    out = pd.concat(dfs, ignore_index=True)
    if "domain" not in out.columns:
        raise RuntimeError("Failure CSVs must include a 'domain' column.")
    if "query" not in out.columns:
        raise RuntimeError("Failure CSVs must include a 'query' column.")
    out["query_norm"] = out["query"].map(normalize_query)
    # Standardize retrieved fields
    ren = {
        "top1_doc_id": "retrieved_doc_id",
        "top1_text_description": "retrieved_text_description",
    }
    out = out.rename(columns={k: v for k, v in ren.items() if k in out.columns})
    return out


def dedup_gt(gt_df: pd.DataFrame, audit_dir: Path) -> pd.DataFrame:
    """Collapse GT to one row per (domain, query_norm) using longest caption."""
    dupes = (
        gt_df.groupby(["domain", "query_norm"])
        .size()
        .reset_index(name="n")
        .query("n > 1")
    )

    audit_dir.mkdir(parents=True, exist_ok=True)

    if not dupes.empty:
        collisions = gt_df.merge(
            dupes[["domain", "query_norm"]],
            on=["domain", "query_norm"],
            how="inner",
        )
        safe_to_csv(collisions, audit_dir / "gt_query_collisions.csv")
        print(
            f"[INFO] Found {len(dupes)} GT query collisions; "
            f"wrote details to {audit_dir/'gt_query_collisions.csv'}"
        )

    gt_df["caption_len"] = gt_df["gt_text_description"].astype(str).str.len()
    idx = gt_df.groupby(["domain", "query_norm"])["caption_len"].idxmax()
    unique = gt_df.loc[
        idx, ["domain", "query_norm", "gt_image_filename", "gt_text_description"]
    ].copy()

    print(f"[INFO] GT rows before de-dup: {len(gt_df)}, after de-dup: {len(unique)}")
    return unique


def merge_failures_with_gt(fails: pd.DataFrame, gt_unique: pd.DataFrame) -> pd.DataFrame:
    merged = fails.merge(
        gt_unique,
        on=["domain", "query_norm"],
        how="left",
        validate="m:1",  # ensure many-to-one
    )

    # Column selection/order
    cols = [
        "domain",
        "model",
        "configuration",
        "bucket",
        "query",
        "gt_image_filename",
        "gt_text_description",
        "retrieved_doc_id",
        "retrieved_text_description",
        "top1_score_raw",
        "top1_score_normalized",
        "top2_score_raw",
        "margin_12_raw",
        "margin_1k_raw",
        "entropy",
        "near_miss_bin",
        "source_csv",
    ]
    cols = [c for c in cols if c in merged.columns]
    merged = merged[cols].copy()

    # Empty column for manual labeling
    merged["error_type"] = ""
    return merged


def write_outputs(merged: pd.DataFrame, out_combined: Path, per_model_dir: Path):
    safe_to_csv(merged, out_combined)
    print(f"[OK] Wrote combined annotation CSV -> {out_combined.resolve()}")

    per_model_dir.mkdir(parents=True, exist_ok=True)
    for model, dfm in merged.groupby(merged.get("model", pd.Series(["all"] * len(merged)))):
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(model))
        outp = per_model_dir / f"{safe}__failures_for_taxonomy.csv"
        safe_to_csv(dfm, outp)
        print(f"[OK] Wrote per-model CSV -> {outp.resolve()}")


def save_domain_samples(merged: pd.DataFrame, per_domain: int, out_path: Path):
    samples = []
    for dom, dfd in merged.groupby("domain"):
        n = min(per_domain, len(dfd))
        samples.append(dfd.sample(n=n, random_state=42))
    sample_df = pd.concat(samples, ignore_index=True)
    safe_to_csv(sample_df, out_path)
    print(f"[OK] Wrote domain-balanced sample ({per_domain}/domain) -> {out_path.resolve()}")


def plot_error_hist(in_csv: Path, out_png: Path):
    d = pd.read_csv(in_csv, encoding="utf-8")
    d = d[d["error_type"].astype(str).str.len() > 0]
    if d.empty:
        print("[WARN] No labeled rows with 'error_type' found; skipping plot.")
        return
    counts = d["error_type"].value_counts().sort_values(ascending=False)
    ax = counts.plot(kind="bar", rot=30, figsize=(7, 4))
    ax.set_xlabel("Error type")
    ax.set_ylabel("Count")
    ax.set_title("Error-type frequencies")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=300)
    print(f"[OK] Saved error-type bar chart -> {out_png.resolve()}")


def main():
    ap = argparse.ArgumentParser(description="Merge failures with GT for taxonomy labeling.")
    ap.add_argument("--pubmed_jsonl", default="pubmed_merged/pubmed_merged_caption_context_noimg.jsonl")
    ap.add_argument("--chemistry_jsonl", default="chemistry_merged/chemistry_merged_caption_context_noimg.jsonl")
    ap.add_argument("--fail_csv", nargs="+", default=[
        "outputs/new_zip_csv_files/new_zip_csv_files/colqwen2__top1_wrong__failure_spotcheck_examples.csv",
        "outputs/new_zip_csv_files/new_zip_csv_files/dse-qwen2-__top1_wrong__failure_spotcheck_examples.csv",
        "outputs/new_zip_csv_files/new_zip_csv_files/gme-qwen2-__top1_wrong__failure_spotcheck_examples.csv",
    ])
    ap.add_argument("--out_combined", default="annotation/merged_failures_for_taxonomy.csv")
    ap.add_argument("--out_per_model_dir", default="annotation/per_model")
    ap.add_argument("--out_sample", default="annotation/sample_for_labeling.csv")
    ap.add_argument("--sample_per_domain", type=int, default=25)
    ap.add_argument("--plot_from", default=None, help="CSV with labeled 'error_type' to plot frequencies.")
    ap.add_argument("--plot_out", default="annotation/error_type_frequencies.png")
    args = ap.parse_args()

    # 1) Load GT
    pub = load_gt_jsonl(Path(args.pubmed_jsonl), "Biomedical")
    chem = load_gt_jsonl(Path(args.chemistry_jsonl), "Chemistry")
    gt = pd.concat([pub, chem], ignore_index=True)

    # 2) De-dup GT to one row per (domain, query_norm)
    gt_unique = dedup_gt(gt, audit_dir=Path("annotation"))

    # 3) Load failures
    fails = load_failures_csv(args.fail_csv)

    # 4) Merge
    merged = merge_failures_with_gt(fails, gt_unique)

    # Report missing matches
    n_missing = merged["gt_text_description"].isna().sum()
    if n_missing:
        print(f"[WARN] {n_missing} failures had no GT match (check normalization or data). "
              f"See 'annotation/gt_query_collisions.csv' if duplicates exist.")

    # 5) Write outputs
    write_outputs(merged, Path(args.out_combined), Path(args.out_per_model_dir))

    # 6) Optional: small balanced sample for quick manual labeling
    if args.sample_per_domain > 0:
        save_domain_samples(merged, args.sample_per_domain, Path(args.out_sample))

    # 7) Optional: plot frequencies after you label `error_type`
    if args.plot_from:
        plot_error_hist(Path(args.plot_from), Path(args.plot_out))

    # Print taxonomy legend for convenience
    taxonomy = [
        "Numeric/Unit mismatch",
        "Lexical drift",
        "Figure-type confusion",
        "Abbreviation/alias",
        "Cross-modal mismatch",
        "Near-duplicate",
        "Truncation/context loss",
        "Ambiguous query",
    ]
    print("\nLabel each row with one of these error types:")
    for t in taxonomy:
        print(" -", t)


if __name__ == "__main__":
    main()
