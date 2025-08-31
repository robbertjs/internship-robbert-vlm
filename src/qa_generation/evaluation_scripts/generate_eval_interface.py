import pandas as pd
from pathlib import Path
import json
import re
import shutil
import zipfile

# set paths
CSV_PATH = Path("subset_eval_log.csv")
OUTPUT_HTML = Path("qa_eval_interface_subset.html")
FIGURE_OUTPUT_DIR = OUTPUT_HTML.parent / "figures"
ZIP_OUTPUT = OUTPUT_HTML.with_suffix(".zip")

# map with figures per domain
FIGURE_DIRS = {
    "biology": Path("output/pubmed/figures"),
    "chemistry": Path("output/chemistry/figures"),
}

# map with chunks.json per domain
CHUNK_JSON_DIRS = {
    "biology": Path("/Users/sierhuisr/Downloads/elsevier/output/pubmed_sample/papers_pubmed"),
    "chemistry": Path("/Users/sierhuisr/Downloads/elsevier/output/chemistry_sample/papers_chemistry"),
}

# make figures / dir
FIGURE_OUTPUT_DIR.mkdir(exist_ok=True)

# load CSV
df = pd.read_csv(CSV_PATH)

# start HTML
html = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>QA Evaluation</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 960px; margin: auto; }
        .qa-block { border: 1px solid #ccc; padding: 20px; margin-bottom: 40px; }
        img { max-width: 100%; max-height: 400px; display: block; margin: 10px 0; }
        select, textarea { font-size: 16px; }
        label { font-weight: bold; margin-top: 10px; display: block; }
        button { margin: 20px 0; font-size: 16px; padding: 10px 15px; }
        textarea { width: 100%; }
    </style>
</head>
<body>
<h1>QA Evaluation Interface (Subset)</h1>
<p>Score each query from <b>0 (irrelevant)</b> to <b>3 (excellent)</b> based on how well it matches the figure, caption, and context.</p>
<ul>
  <li><b>3 - Excellent</b>: Highly relevant, clearly grounded in image + text</li>
  <li><b>2 - Good</b>: On-topic but not fully specific</li>
  <li><b>1 - Weak</b>: Vaguely related</li>
  <li><b>0 - Irrelevant</b>: Hallucinated or off-topic</li>
</ul>
<hr>

<script>
// Load stored values on page load
window.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-key]').forEach(el => {
        const key = el.dataset.key;
        const saved = localStorage.getItem(key);
        if (saved !== null) el.value = saved;
    });
});

// Save on change
function saveScore(e) {
    const el = e.target;
    const key = el.dataset.key;
    const value = el.value;
    localStorage.setItem(key, value);
}

// Export all scores and comments to JSON
function exportScores() {
    const scores = {};
    document.querySelectorAll('[data-key]').forEach(el => {
        scores[el.dataset.key] = el.value;
    });
    const blob = new Blob([JSON.stringify(scores, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'qa_scores.json';
    a.click();
    URL.revokeObjectURL(url);
}
</script>

<button onclick="exportScores()">📥 Export scores as JSON</button>
"""

# process CSV rows
for _, row in df.iterrows():
    pdf_id = str(row["pdf_id"])
    domain = str(row["domain"])
    chunk_id = str(row["chunk_id"])
    caption = str(row["caption"])
    preview = str(row["context_preview"])
    question = str(row["question"])

    # search complete context
    full_context = preview
    chunk_path = CHUNK_JSON_DIRS[domain] / pdf_id / "chunks.json"

    if chunk_path.exists():
        try:
            with open(chunk_path, encoding="utf-8") as f:
                file_data = json.load(f)
                chunks = file_data.get("chunks", [])
                for chunk in chunks:
                    if isinstance(chunk, dict) and chunk.get("chunk_id") == chunk_id:
                        full_context = chunk.get("context", preview)
                        break
        except Exception as e:
            print(f"[!] Fout bij openen/parsen van {chunk_path}: {e}")
    else:
        print(f"[!] chunks.json niet gevonden voor {pdf_id}")

    # search figure file
    image_filename = None
    figure_folder = FIGURE_DIRS.get(domain)

    match = re.match(r"(figure|table)_(\d+)", chunk_id.lower())
    if match:
        prefix = match.group(1).capitalize()
        number = match.group(2)
        search_fragment = f"{pdf_id}-{prefix}{number}"

        if figure_folder:
            for img_path in figure_folder.glob("*.png"):
                if search_fragment in img_path.name:
                    # Kopieer naar figures/ map
                    new_img_path = FIGURE_OUTPUT_DIR / img_path.name
                    shutil.copyfile(img_path, new_img_path)
                    image_filename = f"figures/{img_path.name}"
                    break

    if image_filename is None:
        print(f"[!] Geen figuur gevonden voor: {pdf_id} / {chunk_id}")
        continue

    unique_key = f"{pdf_id}_{chunk_id}"

    html += f"""
<div class="qa-block">
    <label>Domain:</label>
    <div>{domain}</div>

    <label>PDF ID:</label>
    <div>{pdf_id}</div>

    <label>Figure:</label>
    <img src="{image_filename}" alt="Figure not found">

    <label>Caption:</label>
    <div>{caption}</div>

    <label>Context:</label>
    <details><summary>{preview}</summary><div>{full_context}</div></details>

    <label>Generated Query:</label>
    <div>{question}</div>

    <label>Relevance Score:</label>
    <select data-key="{unique_key}" onchange="saveScore(event)">
        <option value="">Select...</option>
        <option value="3">3 - Excellent</option>
        <option value="2">2 - Good</option>
        <option value="1">1 - Weak</option>
        <option value="0">0 - Irrelevant</option>
    </select>

    <label>Comment (optional):</label>
    <textarea data-key="{unique_key}_comment" onchange="saveScore(event)" rows="3"></textarea>
</div>
"""

html += "</body></html>"

# write HTML-file
with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
    f.write(html)

print(f"[✓] HTML bestand opgeslagen: {OUTPUT_HTML.resolve()}")

# make zip file from all
with zipfile.ZipFile(ZIP_OUTPUT, "w", zipfile.ZIP_DEFLATED) as zipf:
    zipf.write(OUTPUT_HTML, OUTPUT_HTML.name)
    for img_file in FIGURE_OUTPUT_DIR.glob("*.png"):
        zipf.write(img_file, f"figures/{img_file.name}")

print(f"[✓] ZIP-bestand aangemaakt: {ZIP_OUTPUT.resolve()}")
