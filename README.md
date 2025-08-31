# Vision–Language Retrieval & Question Generation from Scientific PDFs

This repository supports my MSc AI thesis project at Elsevier, which focuses on building and evaluating retrieval pipelines for scientific documents.  
The goal is to develop a benchmark for figure/table-driven information needs and evaluate both text-based and multimodal models.

---

## Repository Structure

- `src/` and `scripts/`  
  Thesis-specific scripts and evaluation code (e.g., `taxonomy.py`, `bm25_python.py`, etc.).

- `external/colpali/`  
  A **git submodule** pointing to my fork of [Colpali-Reproducibility](https://github.com/JingfenQiao/Colpali-Reproducibility).  
  This submodule lives at [robbertjs/Elsevier-Evaluation](https://github.com/robbertjs/Elsevier-Evaluation), where I applied my thesis modifications.

---

## Upstream Reference

The submodule `external/colpali/` is based on the repository  
👉 [JingfenQiao/Colpali-Reproducibility](https://github.com/JingfenQiao/Colpali-Reproducibility).

I forked this repository ([robbertjs/Elsevier-Evaluation](https://github.com/robbertjs/Elsevier-Evaluation)) and adapted it for evaluation in this project.

---

## Thesis Modifications

The following files were changed compared to upstream:

- `colpali_engine/models/qwen2/colqwen2/processing_colqwen2.py`
- `vidore-benchmark/src/vidore_benchmark/build_index.py`
- `vidore-benchmark/src/vidore_benchmark/main.py`
- `vidore-benchmark/src/vidore_benchmark/retrievers/colqwen2_retriever_text_image.py`
- `vidore-benchmark/src/vidore_benchmark/retrievers/dse_qwen2_retriever_text_image.py`
- `vidore-benchmark/src/vidore_benchmark/retrievers/gme_qwen2_retriever_text_image.py`

These changes implement evaluation functionality, additional retrievers, and integration for thesis experiments.

---

## Cloning the Repository

To clone this repository with the submodule:

```bash
git clone https://github.com/elsevier-health/internship-robbert-vlm.git
cd internship-robbert-vlm
git submodule update --init --recursive
