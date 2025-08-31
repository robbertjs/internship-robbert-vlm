"""embed_chunks.py

Loads “qa_*.json” files of chunked captions and contexts from S3, builds input texts,
encodes them with the Snowflake Arctic SentenceTransformer (normalizing embeddings),
and writes both the NumPy embeddings array and corresponding JSON-lines metadata
back to S3 for downstream retrieval evaluation.

New functionality:
- Allows truncating context to the first N sentences
- Allows using caption only (no context)
- Logs differences if debug mode is enabled
"""

import json
import numpy as np
from tqdm import tqdm
from io import BytesIO
from sentence_transformers import SentenceTransformer
from retrieval_pipeline.credentials.s3_session import get_s3_session
import nltk
from nltk.tokenize import sent_tokenize

nltk.download("punkt")


def parse_s3(s3_path):
    assert s3_path.startswith("s3://")
    bucket, key = s3_path[5:].split("/", 1)
    return bucket, key


def build_input_text(caption, context, n_sentences=2, use_caption_only=False, debug=False):
    """
    constructs input text for embedding model.

    Args:
        caption (str): Figure/table caption
        context (str): Textual context around the figure/table
        n_sentences (int): Number of sentences to include from context
        use_caption_only (bool): If True, only caption is used
        debug (bool): If True, prints debug info

    Returns:
        str: Combined text input
    """
    caption = caption.strip()

    if use_caption_only:
        if debug:
            print("[DEBUG] Using caption only.")
        return caption

    # use sentence tokenizer for cleaner truncation
    sentences = sent_tokenize(context.strip())
    context_snippet = " ".join(sentences[:n_sentences]).strip()

    if debug:
        print("[DEBUG] Caption:", caption)
        print(f"[DEBUG] Context ({n_sentences} sentences):", context_snippet)

    return f"{caption}\n\n{context_snippet}"


def list_qa_files(s3_client, bucket, prefix):
    """Finds all qa_*.json files in the input S3 prefix."""
    paginator = s3_client.get_paginator("list_objects_v2")
    page_iterator = paginator.paginate(Bucket=bucket, Prefix=prefix)

    qa_files = []
    for page in page_iterator:
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".json") and "qa_" in key:
                qa_files.append(key)
    return qa_files


def main(
    input_s3_prefix,
    output_embedding_s3_path,
    output_metadata_s3_path,
    max_chunks=None,
    n_sentences=2,
    use_caption_only=False,
    debug=False,
):
    print("Authenticating to S3...")
    s3, s3_client = get_s3_session()

    print("Loading Arctic Embed model...")
    model = SentenceTransformer("Snowflake/snowflake-arctic-embed-l-v2.0")

    bucket, prefix = parse_s3(input_s3_prefix)
    qa_keys = list_qa_files(s3_client, bucket, prefix)
    print(f"Found {len(qa_keys)} QA files under prefix.")

    all_embeddings = []
    metadata = []

    for key in tqdm(qa_keys, desc="Processing QA files"):
        if max_chunks is not None and len(all_embeddings) >= max_chunks:
            break

        obj = s3.Object(bucket, key)
        raw_data = obj.get()["Body"].read().decode("utf-8")

        try:
            chunks = json.loads(raw_data)
        except json.JSONDecodeError:
            print(f"Skipping {key} due to JSON decoding error.")
            continue

        if not chunks:
            print(f"Skipping {key} because it is empty.")
            continue

        for entry in chunks:
            if max_chunks is not None and len(all_embeddings) >= max_chunks:
                break

            if "caption" not in entry or "context" not in entry:
                print(f"Skipping chunk in {key} due to missing 'caption' or 'context'.")
                continue

            chunk_id = f"{entry['pdf_id']}_{entry['chunk_id']}"
            text = build_input_text(
                entry["caption"],
                entry["context"],
                n_sentences=n_sentences,
                use_caption_only=use_caption_only,
                debug=debug,
            )

            embedding = model.encode(text, normalize_embeddings=True)

            all_embeddings.append(embedding)
            metadata.append({
                "chunk_id": chunk_id,
                "pdf_id": entry["pdf_id"],
                "text": text
            })

    print(f"Writing {len(all_embeddings)} embeddings to S3...")
    emb_buf = BytesIO()
    np.save(emb_buf, np.stack(all_embeddings))
    emb_buf.seek(0)
    out_bucket, out_key = parse_s3(output_embedding_s3_path)
    s3_client.upload_fileobj(emb_buf, out_bucket, out_key)

    print(f"Writing metadata for {len(metadata)} chunks to S3...")
    meta_buf = BytesIO()
    for item in metadata:
        meta_buf.write((json.dumps(item) + "\n").encode("utf-8"))
    meta_buf.seek(0)
    out_bucket, out_key = parse_s3(output_metadata_s3_path)
    s3_client.upload_fileobj(meta_buf, out_bucket, out_key)

    print("done embedding all chunks.")
