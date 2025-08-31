"""embed_queries.py

Loads “qa_*.json” files of chunked entries from S3, extracts each entry’s `question`, encodes them with the Snowflake Arctic SentenceTransformer (normalizing embeddings), and writes both the NumPy embeddings array and corresponding JSON-lines metadata (including `query_id` linked to its ground-truth `chunk_id`) back to S3 for downstream retrieval evaluation.
"""

import json
import numpy as np
from tqdm import tqdm
from io import BytesIO
from sentence_transformers import SentenceTransformer
from nltk.tokenize import sent_tokenize
from retrieval_pipeline.credentials.s3_session import get_s3_session


def parse_s3(s3_path):
    assert s3_path.startswith("s3://")
    bucket, key = s3_path[5:].split("/", 1)
    return bucket, key


def list_qa_files(s3_client, bucket, prefix):
    paginator = s3_client.get_paginator("list_objects_v2")
    page_iterator = paginator.paginate(Bucket=bucket, Prefix=prefix)

    qa_files = []
    for page in page_iterator:
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".json") and "qa_" in key:
                qa_files.append(key)
    return qa_files


def build_query_text(question, caption=None, context=None, n_sentences_context=0):
    """
    Build the query input text for embedding.
    By default, only the question is included.
    Optionally, the caption and context (first N sentences) can be prepended.
    """
    parts = []

    if caption:
        parts.append(caption.strip())

    if context and n_sentences_context > 0:
        sentences = sent_tokenize(context.strip())
        parts.extend(sentences[:n_sentences_context])

    parts.append(question.strip()) 
    return "\n\n".join(parts)


def main(input_s3_prefix, output_embedding_s3_path, output_metadata_s3_path,
         max_queries=None, use_caption=False, n_sentences_context=0):
    print("authenticating to S3...")
    s3, s3_client = get_s3_session()

    print("loading Arctic Embed model...")
    model = SentenceTransformer("Snowflake/snowflake-arctic-embed-l-v2.0")

    bucket, prefix = parse_s3(input_s3_prefix)
    qa_keys = list_qa_files(s3_client, bucket, prefix)
    print(f"found {len(qa_keys)} QA files under prefix.")

    all_embeddings = []
    metadata = []

    for key in tqdm(qa_keys, desc="Embedding queries"):
        if max_queries is not None and len(all_embeddings) >= max_queries:
            break

        obj = s3.Object(bucket, key)
        raw_data = obj.get()["Body"].read().decode("utf-8")
        try:
            chunks = json.loads(raw_data)
        except json.JSONDecodeError:
            print(f"skipping {key} due to JSON error.")
            continue

        for idx, entry in enumerate(chunks):
            question = entry.get("question")
            caption = entry.get("caption")
            context = entry.get("context")

            if not question:
                continue

            if max_queries is not None and len(all_embeddings) >= max_queries:
                break

            chunk_id = f"{entry['pdf_id']}_{entry['chunk_id']}"
            query_id = f"{chunk_id}_q"

            # Build query text with flexible inclusion of caption/context
            query_text = build_query_text(
                question=question,
                caption=caption if use_caption else None,
                context=context,
                n_sentences_context=n_sentences_context
            )

            embedding = model.encode(query_text, normalize_embeddings=True)

            all_embeddings.append(embedding)
            metadata.append({
                "query_id": query_id,
                "chunk_id": chunk_id,
                "pdf_id": entry["pdf_id"],
                "question": question
            })

    print(f"saving {len(all_embeddings)} query embeddings to S3...")
    emb_buf = BytesIO()
    np.save(emb_buf, np.stack(all_embeddings))
    emb_buf.seek(0)
    out_bucket, out_key = parse_s3(output_embedding_s3_path)
    s3_client.upload_fileobj(emb_buf, out_bucket, out_key)

    print(f"saving metadata for {len(metadata)} queries to S3...")
    meta_buf = BytesIO()
    for item in metadata:
        meta_buf.write((json.dumps(item) + "\n").encode("utf-8"))
    meta_buf.seek(0)
    out_bucket, out_key = parse_s3(output_metadata_s3_path)
    s3_client.upload_fileobj(meta_buf, out_bucket, out_key)

    print("done embedding all queries.")
