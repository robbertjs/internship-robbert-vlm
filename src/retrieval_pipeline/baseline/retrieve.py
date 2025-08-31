"""retrieve.py

Downloads query embeddings, the FAISS index, and chunk metadata from S3, performs an inner-product search for each query (return top_k chunk indices); maps those back to their `chunk_id` strings; and writes out JSON-lines results (one entry per query) to S3 for downstream metric computation.
"""

import json
import faiss, os, tempfile
import numpy as np
from io import BytesIO
from retrieval_pipeline.credentials.s3_session import get_s3_session

def parse_s3(s3_path):
    assert s3_path.startswith("s3://")
    return s3_path[5:].split("/", 1)

def load_embeddings(s3_client, s3_path):
    bucket, key = parse_s3(s3_path)
    buf = BytesIO()
    s3_client.download_fileobj(bucket, key, buf)
    buf.seek(0)
    embeddings = np.load(buf, allow_pickle=False)
    return embeddings.astype("float32")



def load_metadata(s3_client, s3_path):
    bucket, key = parse_s3(s3_path)
    buf = BytesIO()
    s3_client.download_fileobj(bucket, key, buf)
    buf.seek(0)
    return [json.loads(line) for line in buf.readlines()]

def load_faiss_index(s3_client, s3_path):
    bucket, key = parse_s3(s3_path)

    # download to a temp file
    fd, tmp_path = tempfile.mkstemp(suffix=".index")
    os.close(fd)
    with open(tmp_path, "wb") as f:
        s3_client.download_fileobj(bucket, key, f)

    # read it natively
    index = faiss.read_index(tmp_path)
    os.remove(tmp_path)
    return index

def main(
    query_embedding_s3_path,
    chunk_metadata_s3_path,
    faiss_index_s3_path,
    output_s3_path,
    top_k=10
):
    print("authenticating...")
    _, s3_client = get_s3_session()

    print("loading query embeddings...")
    query_embeddings = load_embeddings(s3_client, query_embedding_s3_path)

    print("loading FAISS index...")
    index = load_faiss_index(s3_client, faiss_index_s3_path)

    print("loading chunk metadata...")
    metadata = load_metadata(s3_client, chunk_metadata_s3_path)
    chunk_ids = [m["chunk_id"] for m in metadata]

    print("performing retrieval...")

    scores, indices = index.search(query_embeddings, top_k)

    results = []
    for q_idx, retrieved in enumerate(indices):
        result = {
            "query_index": q_idx,
            "retrieved_chunks": [chunk_ids[i] for i in retrieved]
        }
        results.append(result)

    print("uploading results to S3...")
    buf = BytesIO()
    for res in results:
        buf.write((json.dumps(res) + "\n").encode("utf-8"))
    buf.seek(0)

    out_bucket, out_key = parse_s3(output_s3_path)
    s3_client.upload_fileobj(buf, out_bucket, out_key)

    print("retrieval complete.")
