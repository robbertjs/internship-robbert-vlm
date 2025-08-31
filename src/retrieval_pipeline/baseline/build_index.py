"""build_index.py

Downloads the NumPy embeddings array from S3, casst it to float32, builds a FAISS flat Inner-Product index (suitable for normalized vectors), writes the `.index` file to a temporary local path, and uploads it back to S3 for use in retrieval.
"""

import faiss, os, tempfile
import numpy as np
from io import BytesIO
from retrieval_pipeline.credentials.s3_session import get_s3_session

def parse_s3(s3_path):
    assert s3_path.startswith("s3://")
    return s3_path[5:].split("/", 1)

def main(embedding_s3_path, index_s3_path):
    print("authenticating to S3...")
    _, s3_client = get_s3_session()

    # donwload embeddings
    emb_bucket, emb_key = parse_s3(embedding_s3_path)
    emb_buf = BytesIO()
    s3_client.download_fileobj(emb_bucket, emb_key, emb_buf)
    emb_buf.seek(0)
    embeddings = np.load(emb_buf).astype("float32")

    # build faiss index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # write to temporary file
    fd, tmp_path = tempfile.mkstemp(suffix=".index")
    os.close(fd)
    faiss.write_index(index, tmp_path)

    # upload to s3
    idx_bucket, idx_key = parse_s3(index_s3_path)
    with open(tmp_path, "rb") as f:
        s3_client.upload_fileobj(f, idx_bucket, idx_key)
    os.remove(tmp_path)

    print("index built and uploaded.")
