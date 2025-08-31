"""
count_figures_tables.py

Count and visualize the distribution of figure types (Figure vs Table) per domain.

What it does
- Loads two JSONL files (biomedical + chemistry) without images.
- Infers figure type from the image filename (robust, case-insensitive).
- Produces:
  * Stacked bar chart as PDF and PNG: figure_table_distribution.(pdf|png)
  * A small LaTeX table (printed to stdout) with counts and totals.

Inputs (edit paths below if needed):
- converted_jsonl_pubmed/pubmed_passages_caption_context_noimg.jsonl
- converted_jsonl_chemistry/chemistry_passages_caption_context_noimg.jsonl

Notes
- Heuristic classification: filenames containing "table" → Table; otherwise look for "fig" or "figure".
- If your JSONL schema ever includes an explicit fig type, prefer that over filename heuristics.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import re

# ---- paths (edit if needed)
pubmed_path = Path("converted_jsonl_pubmed/pubmed_passages_caption_context_noimg.jsonl")
chem_path   = Path("converted_jsonl_chemistry/chemistry_passages_caption_context_noimg.jsonl")

def load_with_domain(path, domain):
    """Robust JSONL reader (tolerates blank lines) and tags with domain."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["domain"] = domain
    return df

pub = load_with_domain(pubmed_path, "Biomedical")
chem = load_with_domain(chem_path, "Chemistry")
df = pd.concat([pub, chem], ignore_index=True)

if "image_filename" not in df.columns:
    raise RuntimeError("Expected column 'image_filename' in inputs; not found.")

# ---- classify figure vs table from filename (case-insensitive)
def figtype_from_filename(name: str) -> str:
    # examples: "PMC10000173-Table1-1.png", "…-Figure2-1.png", "…-FigS3.png"
    s = (name or "").lower()
    if "table" in s:
        return "Table"
    # match "figure" or "fig" as standalone-ish tokens; tolerate suffixes (e.g., FigS3)
    if re.search(r"(^|[^a-z])fig(ure)?([^a-z]|$)", s):
        return "Figure"
    # fallback: pdffigures2.0 outputs are nearly always Figure/Table
    return "Figure"

df["fig_type"] = df["image_filename"].map(figtype_from_filename)

# ---- counts and percentages
counts = df.groupby(["domain", "fig_type"]).size().rename("count").reset_index()
totals = counts.groupby("domain")["count"].transform("sum")
counts["percent"] = (counts["count"] / totals * 100).round(1)

# ---- pivot for plotting
pivot_counts = counts.pivot(index="domain", columns="fig_type", values="count").fillna(0).astype(int)
pivot_perc   = counts.pivot(index="domain", columns="fig_type", values="percent").fillna(0.0)

# Ensure consistent column order
for col in ["Figure", "Table"]:
    if col not in pivot_counts.columns:
        pivot_counts[col] = 0
        pivot_perc[col] = 0.0
pivot_counts = pivot_counts[["Figure", "Table"]]
pivot_perc   = pivot_perc[["Figure", "Table"]]

# ---- plot (stacked bars, no explicit colors)
ax = pivot_counts.plot(kind="bar", stacked=True, figsize=(6, 4), rot=0)
ax.set_xlabel("")
ax.set_ylabel("Count")
ax.set_title("Distribution of Figure Types by Domain")

# annotate with percentages on each stack
for i, domain in enumerate(pivot_counts.index):
    cumulative = 0
    for kind in pivot_counts.columns:
        val = pivot_counts.loc[domain, kind]
        perc = pivot_perc.loc[domain, kind]
        if val > 0:
            ax.text(i, cumulative + val/2, f"{perc:.1f}%", ha="center", va="center", fontsize=9)
        cumulative += val

plt.tight_layout()
plt.savefig("figure_table_distribution.pdf")
plt.savefig("figure_table_distribution.png", dpi=300)
print("Saved: figure_table_distribution.pdf / .png")

# ---- also print a tiny LaTeX table you can paste
latex_tab = (
    pivot_counts.assign(Total=pivot_counts.sum(axis=1))
    .reset_index()
    .rename(columns={"domain": "Domain"})
)
print("\nLaTeX table (copy-paste into your thesis):\n")
print(r"\begin{table}[ht]")
print(r"\centering")
print(r"\begin{tabular}{lrrr}")
print(r"\toprule")
print(r"Domain & Figures & Tables & Total \\")
print(r"\midrule")
for _, row in latex_tab.iterrows():
    print(f"{row['Domain']} & {int(row['Figure'])} & {int(row['Table'])} & {int(row['Total'])} \\\\")
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\caption{Counts of figures vs.\ tables per domain (inferred from filenames).}")
print(r"\label{tab:fig_table_distribution}")
print(r"\end{table}")
