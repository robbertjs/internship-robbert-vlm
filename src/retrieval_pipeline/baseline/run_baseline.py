"""run.py

full baseline pipeline for a given domain: reloads each module, construct S3 paths for chunk/query embeddings, metadata, FAISS index, and retrieval outputs, and then runs `embed_chunks`, `embed_queries`, `build_index`, `retrieve`, and `evaluate` with the appropriate arguments (including optional caps on chunks/queries and configurable top_k).
"""

import sys
sys.path.append('/Workspace/Operations-DataScienceLifeSciences/Internships/2025/VLM-Eval-Internship-Robbert/internship-robbert-vlm/src')

def run_baseline_pipeline(
    domain: str,
    s3_prefix: str,
    base_s3_path: str = "s3://canary-data-science/robbert",
    max_chunks: int = None,
    max_queries: int = None,
    top_k: int = 10,
):
    import sys, importlib
    from retrieval_pipeline.credentials.s3_session import get_s3_session
    from retrieval_pipeline.baseline import embed_chunks, embed_queries, build_index, retrieve, evaluate

    # reload
    importlib.reload(embed_chunks)
    importlib.reload(embed_queries)
    importlib.reload(build_index)
    importlib.reload(retrieve)
    importlib.reload(evaluate)

    print(f"=== Running pipeline for {domain.upper()} ===")

    version = "caption+2_sentence"

    chunk_emb_path = f"{base_s3_path}/embeddings/{domain}_{version}_chunk_embeddings.npy"
    chunk_meta_path = f"{base_s3_path}/embeddings/{domain}_{version}_chunk_metadata.jsonl"
    query_emb_path = f"{base_s3_path}/embeddings/{domain}_{version}_query_embeddings.npy"
    query_meta_path = f"{base_s3_path}/embeddings/{domain}_{version}_query_metadata.jsonl"
    faiss_index_path = f"{base_s3_path}/faiss/{domain}_{version}_chunks.index"
    retrieval_output_path = f"{base_s3_path}/retrieval/{domain}_{version}_top{top_k}.jsonl"

    # # embed Chunks
    # embed_chunks.main(
    #     input_s3_prefix=s3_prefix,
    #     output_embedding_s3_path=chunk_emb_path,
    #     output_metadata_s3_path=chunk_meta_path,
    #     max_chunks=max_chunks,
    #     use_caption_only=False,  # false means use caption + context
    #     n_sentences=2
    # )

    # embed Queries
    embed_queries.main(
        input_s3_prefix=s3_prefix,
        output_embedding_s3_path=query_emb_path,
        output_metadata_s3_path=query_meta_path,
        max_queries=max_queries,
        use_caption=False, 
        n_sentences_context=0
    )

    # build FAISS index
    build_index.main(
        embedding_s3_path=chunk_emb_path,
        index_s3_path=faiss_index_path
    )

    # retrieve
    retrieve.main(
        query_embedding_s3_path=query_emb_path,
        chunk_metadata_s3_path=chunk_meta_path,
        faiss_index_s3_path=faiss_index_path,
        output_s3_path=retrieval_output_path,
        top_k=top_k
    )

    # evaluate
    evaluate.main(
        retrieved_results_s3=retrieval_output_path,
        chunk_metadata_s3=chunk_meta_path,
        query_metadata_s3=query_meta_path
    )


