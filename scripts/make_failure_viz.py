"""
make_failure_viz.py

Generate failure analysis figures from *_failure_all_examples__k5.csv files.
Works with either a directory or a ZIP containing those CSVs.

Figures produced (into --outdir):
- histograms/ : normalized top1 score distributions per model × domain
- heatmaps/   : mean normalized score by configuration × domain per model
- decay/      : average raw score decay over ranks (1..5), per model/domain/config and aggregated
- nearmiss/   : near-miss proportions (in_2_5, in_6_10, off_10) per model/domain/config
- boxplots/   : normalized top1 score distribution by configuration per model × domain

CLI:
--input  : ZIP or directory containing *_failure_all_examples__k5.csv
--outdir : output directory for figures

Notes:
- Expects columns like: domain, top1_score_normalized; optional: configuration, topk_scores_raw_json, near_miss_bin.
- Uses matplotlib only (no seaborn).
"""

import argparse
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_all_failures(input_path: Path) -> pd.DataFrame:
    """
    Load all per-model *_failure_all_examples__k5.csv files from a ZIP or directory.
    Adds a 'model' column (from filename) and ensures key numeric columns are numeric.
    """
    extract_root = input_path
    tmp_dir = None

    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        tmp_dir = input_path.with_suffix("")  # /path/to/zip -> /path/to/zip (folder)
        _ensure_dir(tmp_dir)
        with zipfile.ZipFile(input_path, "r") as z:
            z.extractall(tmp_dir)
        extract_root = tmp_dir

    # find *_failure_all_examples__k5.csv
    csv_files = list(Path(extract_root).rglob("*_failure_all_examples__k5.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "No files matching *_failure_all_examples__k5.csv were found in the given input."
        )

    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        # Model from filename (before first "__")
        # e.g., "gme-qwen2-__top1_wrong__failure_all_examples__k5.csv" -> "gme-qwen2-"
        model = f.name.split("__")[0]
        df["model"] = model

        # Some runs include 'configuration' in CSV; if not, set 'unknown'
        if "configuration" not in df.columns:
            df["configuration"] = "unknown"

        # Basic numeric cleanup
        for col in [
            "top1_score_raw",
            "top1_score_normalized",
            "top2_score_raw",
            "margin_12_raw",
            "margin_1k_raw",
            "entropy",
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)

    # Minimal sanity checks
    required = {"domain", "model", "top1_score_normalized"}
    missing = required - set(all_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSVs: {missing}")

    return all_df


def save_histograms(df: pd.DataFrame, outdir: Path):
    d = _ensure_dir(outdir / "histograms")
    for (model, domain), sub in df.groupby(["model", "domain"]):
        vals = sub["top1_score_normalized"].dropna().values
        if vals.size == 0:
            continue
        fig = plt.figure(figsize=(6, 4))
        ax = fig.add_subplot(111)
        ax.hist(vals, bins=10, alpha=0.8)
        ax.set_title(f"Score distribution (normalized) — {model} / {domain}")
        ax.set_xlabel("top1_score_normalized")
        ax.set_ylabel("Frequency")
        fig.tight_layout()
        fig.savefig(d / f"hist_norm_{model}_{domain}.png", dpi=200)
        plt.close(fig)


def plot_heatmap(matrix: pd.DataFrame, title: str, path: Path, cbar_label: str = "Mean normalized score"):
    # Simple matplotlib heatmap with annotations; no external deps.
    if matrix.empty:
        return
    fig = plt.figure(figsize=(6, max(2, 0.4 * len(matrix.index) + 1)))
    ax = fig.add_subplot(111)
    data = matrix.values.astype(float)
    im = ax.imshow(data, aspect="auto")
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(matrix.index.tolist())
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns.tolist(), rotation=45, ha="right")
    ax.set_title(title)
    # annotations
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_heatmaps(df: pd.DataFrame, outdir: Path):
    d = _ensure_dir(outdir / "heatmaps")
    for model, sub in df.groupby("model"):
        pivot = (
            sub.pivot_table(
                index="configuration",
                columns="domain",
                values="top1_score_normalized",
                aggfunc="mean",
            )
            .sort_index()
        )
        if not pivot.empty:
            plot_heatmap(
                pivot,
                f"Mean normalized score by config × domain — {model}",
                d / f"heat_mean_norm_{model}.png",
            )


def _mean_decay_from_rows(rows: pd.Series):
    """
    rows: Series of JSON strings (each a list of up to 5 floats)
    Returns (ranks[1..5], means).
    """
    ranks = [1, 2, 3, 4, 5]
    sums = np.zeros(5)
    counts = np.zeros(5)
    for s in rows.dropna().values:
        try:
            arr = json.loads(s)
            for i in range(min(5, len(arr))):
                if arr[i] is not None:
                    sums[i] += float(arr[i])
                    counts[i] += 1
        except Exception:
            continue
    means = [(sums[i] / counts[i] if counts[i] > 0 else np.nan) for i in range(5)]
    return ranks, means


def save_score_decay(df: pd.DataFrame, outdir: Path):
    d = _ensure_dir(outdir / "decay")
    if "topk_scores_raw_json" not in df.columns:
        return

    # Per model × domain × configuration
    for (model, domain, config), sub in df.groupby(["model", "domain", "configuration"]):
        ranks, means = _mean_decay_from_rows(sub["topk_scores_raw_json"])
        if all(np.isnan(means)):
            continue
        fig = plt.figure(figsize=(5, 4))
        ax = fig.add_subplot(111)
        ax.plot(ranks, means, marker="o")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlabel("Rank (k)")
        ax.set_ylabel("Mean raw score at rank k")
        ax.set_title(f"Score decay — {model} / {domain} / {config}")
        fig.tight_layout()
        fig.savefig(d / f"decay_{model}_{domain}_{config}.png", dpi=200)
        plt.close(fig)

    # Overview per model × domain (averaging over configs)
    for (model, domain), sub in df.groupby(["model", "domain"]):
        ranks, means = _mean_decay_from_rows(sub["topk_scores_raw_json"])
        if all(np.isnan(means)):
            continue
        fig = plt.figure(figsize=(5, 4))
        ax = fig.add_subplot(111)
        ax.plot(ranks, means, marker="o")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlabel("Rank (k)")
        ax.set_ylabel("Mean raw score at rank k")
        ax.set_title(f"Score decay — {model} / {domain} (all configs)")
        fig.tight_layout()
        fig.savefig(d / f"decay_{model}_{domain}_ALLCONFIGS.png", dpi=200)
        plt.close(fig)


def save_nearmiss(df: pd.DataFrame, outdir: Path):
    if "near_miss_bin" not in df.columns:
        return
    d = _ensure_dir(outdir / "nearmiss")
    bins = ["in_2_5", "in_6_10", "off_10"]
    for (model, domain, config), sub in df.groupby(["model", "domain", "configuration"]):
        counts = sub["near_miss_bin"].value_counts()
        total = counts.sum()
        if total == 0:
            continue
        props = [(counts.get(b, 0) / total) for b in bins]
        fig = plt.figure(figsize=(6, 4))
        ax = fig.add_subplot(111)
        ax.bar(bins, props)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Proportion")
        ax.set_title(f"Near-miss rates — {model} / {domain} / {config}")
        fig.tight_layout()
        fig.savefig(d / f"nearmiss_{model}_{domain}_{config}.png", dpi=200)
        plt.close(fig)


def save_boxplots(df: pd.DataFrame, outdir: Path):
    d = _ensure_dir(outdir / "boxplots")
    for (model, domain), sub in df.groupby(["model", "domain"]):
        vals = sub["top1_score_normalized"].dropna()
        if vals.empty:
            continue
        configs = sub["configuration"].astype(str).unique().tolist()
        data = [sub.loc[sub["configuration"] == cfg, "top1_score_normalized"].dropna().values for cfg in configs]
        fig = plt.figure(figsize=(max(6, 1.5 * len(configs)), 4))
        ax = fig.add_subplot(111)
        ax.boxplot(data, labels=configs, showfliers=False)
        ax.set_title(f"Normalized score by configuration — {model} / {domain}")
        ax.set_xlabel("Configuration")
        ax.set_ylabel("top1_score_normalized")
        fig.tight_layout()
        fig.savefig(d / f"box_norm_{model}_{domain}.png", dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Generate failure analysis visualizations from *_failure_all_examples__k5.csv files.")
    ap.add_argument("--input", required=True, help="ZIP file or directory containing *_failure_all_examples__k5.csv files")
    ap.add_argument("--outdir", required=True, help="Output directory for figures")
    args = ap.parse_args()

    input_path = Path(args.input)
    outdir = _ensure_dir(Path(args.outdir))

    df_all = load_all_failures(input_path)

    # Make all figures
    save_histograms(df_all, outdir)
    save_heatmaps(df_all, outdir)
    save_score_decay(df_all, outdir)
    save_nearmiss(df_all, outdir)
    save_boxplots(df_all, outdir)

    print(f"Done. Figures written to: {outdir}")

if __name__ == "__main__":
    main()
