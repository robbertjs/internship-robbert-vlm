"""
export_failure_images.py

Export PNG images for failed examples listed in failure JSONs.

Workflow
1) Build an in-memory index from JSONL passages:
   - Scans all "*_passages_*.jsonl" under --jsonl-root
   - Collects image base64 by "image_filename" (only rows that include an "image" field)
2) Load one or more failure JSONs (from failure_spotcheck_plus.py or spotcheck_failures.py):
   - Expected structure: [domain][model__config][bucket] -> list of entries
   - Each entry must include "top1_doc_id" (used as image filename)
3) Decode and write PNGs to:
   --outdir/<fail_mode>/<domain>/<model__config>/<bucket>/<image_filename>.png
   - Writes a manifest CSV (export_manifest.csv) summarizing status per item
   - Supports --skip-existing to avoid re-writing files

CLI
--jsonl-root    : root folder containing converted_jsonl_* with *_passages_*.jsonl
--failures      : one or more failure JSON paths (globs allowed if quoted)
--outdir        : output directory for exported PNGs and manifest
--skip-existing : do not overwrite images that already exist
"""

import os, sys, json, glob, csv, argparse, base64
from collections import defaultdict

def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                print(f"[WARN] Bad JSONL line in {path}: {e}")
                continue

def build_image_index(jsonl_root):
    """
    Scans all *passages*.jsonl under jsonl_root and builds:
      index[image_filename] = base64_image_string
    Only keeps entries that actually contain an 'image' field.
    """
    pattern = os.path.join(jsonl_root, "**", "*_passages_*.jsonl")
    files = glob.glob(pattern, recursive=True)
    print(f"[INFO] Indexing images from {len(files)} JSONL files under {jsonl_root} ...")
    idx = {}
    seen = 0
    for fp in files:
        for row in iter_jsonl(fp):
            fn = row.get("image_filename")
            img = row.get("image")
            if not fn or not img:
                continue
            if fn not in idx:  # keep first occurrence
                idx[fn] = img
                seen += 1
        print(f"[INFO] Indexed so far: {seen} images")
    print(f"[INFO] Done. Total indexed images: {len(idx)}")
    return idx

def decode_to_png(b64_str, out_path):
    # Some strings may already be "data:image/png;base64,...."
    if b64_str.startswith("data:"):
        b64_str = b64_str.split(",", 1)[-1]
    data = base64.b64decode(b64_str)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(data)

def load_failures(paths):
    """
    Accepts one or more failure JSON files (combined or per-config).
    Returns a list of (fail_mode, domain, model_config, bucket, query, image_filename).
    We infer fail_mode from the filename suffix if possible; otherwise set 'unknown'.
    """
    rows = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)

        # Try infer fail_mode from filename
        fn = os.path.basename(p)
        if "__top1_wrong" in fn:
            fail_mode = "top1_wrong"
        elif "__not_in_topk" in fn:
            fail_mode = "not_in_topk"
        else:
            fail_mode = "unknown"

        # Expected structure: [domain][model__config][bucket] -> list of entries
        for domain, dct in obj.items():
            for model_cfg, buckets in dct.items():
                for bucket, entries in buckets.items():
                    for e in entries:
                        rows.append((
                            fail_mode,
                            domain,
                            model_cfg,
                            bucket,
                            e.get("query", ""),
                            e.get("top1_doc_id", "")
                        ))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl-root", required=True, help="Folder containing converted_jsonl_* with *_passages_*.jsonl")
    ap.add_argument("--failures", nargs="+", required=True, help="One or more failure JSONs to export (glob OK if quoted by shell)")
    ap.add_argument("--outdir", required=True, help="Where to write decoded PNGs and a manifest CSV")
    ap.add_argument("--skip-existing", action="store_true", help="Don't overwrite images that already exist")
    args = ap.parse_args()

    # Expand globs in --failures (works in PowerShell if quoted)
    failure_files = []
    for pat in args.failures:
        hits = glob.glob(pat)
        if not hits:
            print(f"[WARN] No files matched: {pat}")
        failure_files.extend(hits)
    if not failure_files:
        print("[ERR] No failure JSON files provided or matched.")
        sys.exit(1)

    # Build image index
    idx = build_image_index(args.jsonl_root)

    # Load failure entries
    entries = load_failures(failure_files)
    print(f"[INFO] Loaded {len(entries)} failure entries from {len(failure_files)} files.")

    # Export images
    manifest = []
    missing = 0
    exported = 0

    for fail_mode, domain, model_cfg, bucket, query, image_fn in entries:
        if not image_fn:
            continue
        rel_out = os.path.join(fail_mode, domain, model_cfg, bucket, image_fn)
        out_path = os.path.join(args.outdir, rel_out)

        if args.skip_existing and os.path.exists(out_path):
            manifest.append({
                "fail_mode": fail_mode,
                "domain": domain,
                "model_config": model_cfg,
                "bucket": bucket,
                "query": query,
                "image_filename": image_fn,
                "output_path": out_path,
                "status": "skipped_exists"
            })
            continue

        b64 = idx.get(image_fn)
        if b64 is None:
            missing += 1
            manifest.append({
                "fail_mode": fail_mode,
                "domain": domain,
                "model_config": model_cfg,
                "bucket": bucket,
                "query": query,
                "image_filename": image_fn,
                "output_path": out_path,
                "status": "missing_in_index"
            })
            continue

        try:
            decode_to_png(b64, out_path)
            exported += 1
            status = "exported"
        except Exception as e:
            status = f"error:{e}"

        manifest.append({
            "fail_mode": fail_mode,
            "domain": domain,
            "model_config": model_cfg,
            "bucket": bucket,
            "query": query,
            "image_filename": image_fn,
            "output_path": out_path,
            "status": status
        })

    # Write manifest CSV
    os.makedirs(args.outdir, exist_ok=True)
    man_path = os.path.join(args.outdir, "export_manifest.csv")
    with open(man_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "fail_mode","domain","model_config","bucket","query",
            "image_filename","output_path","status"
        ])
        writer.writeheader()
        writer.writerows(manifest)

    print(f"[INFO] Exported {exported} images. Missing: {missing}.")
    print(f"[INFO] Manifest: {man_path}")

if __name__ == "__main__":
    main()
