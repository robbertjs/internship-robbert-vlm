import subprocess
subprocess.run(["pip", "install", "faiss-cpu"], check=True)

import sys
sys.path.append("/Workspace/Operations-DataScienceLifeSciences/Internships/2025/VLM-Eval-Internship-Robbert/internship-robbert-vlm/src")

from retrieval_pipeline.baseline.run_baseline import run_baseline_pipeline

# run for biology
run_baseline_pipeline(
    domain="pubmed",
    s3_prefix="s3://canary-data-science/robbert/Pubmed_QA_Output/new/",
    max_chunks=None,
    max_queries=None,
    top_k=10,
)

# or chemistry
# run_baseline_pipeline(
#     domain="chemistry",
#     s3_prefix="s3://canary-data-science/robbert/Chemistry_QA_Output/new/",
#     max_chunks=None,
#     max_queries=None,
#     top_k=10,
# )
