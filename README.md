# CSAI 422 — Assignment 4: Retrieval Augmented Generation

## Overview
End-to-end textual RAG pipeline for factual question answering using the PopQA benchmark.
Implements dense retrieval, query expansion, hybrid search, reranking, citation-grounded
generation, and self-reflective RAG.

## Pipeline Components
- **Dataset**: PopQA (500-question evaluation subset, stratified by popularity)
- **Corpus**: 494 Wikipedia passages fetched via wikipedia-api
- **Embedding Model**: sentence-transformers/all-MiniLM-L6-v2
- **Vector Index**: FAISS IndexFlatIP (cosine similarity)
- **Lexical Retrieval**: BM25Okapi via rank_bm25
- **Fusion**: Reciprocal Rank Fusion (RRF, k=60)
- **Reranker**: cross-encoder/ms-marco-MiniLM-L-6-v2
- **LLM**: Llama 3.1 8B via Groq API
- **Self-Reflection**: LLM-based critique with KEEP/REVISE/INSUFFICIENT verdict

## Results Summary

| System | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Baseline Dense | 0.7720 | 0.8320 | 0.7967 |
| + Query Expansion | 0.7700 | 0.8340 | 0.7951 |
| Hybrid + Reranking | 0.8020 | 0.8380 | 0.8167 |
| Self-Reflective RAG | 0.7000* | 0.7600* | 0.7300* |

*Evaluated on 50-question subset due to API rate limits.

## Setup Instructions

### Requirements
```bash
pip install datasets faiss-cpu sentence-transformers rank_bm25 groq transformers torch tqdm wikipedia-api
```

### API Key
Add your Groq API key to Google Colab Secrets as `GROQ_API_KEY`.
Get a free key at: https://console.groq.com

### Running
1. Open `CSAI422_Assignment4_RAG.ipynb` in Google Colab
2. Run all cells in order (Runtime → Run all)
3. Cell 7 takes ~5 minutes (Wikipedia fetching)
4. Cell 23 takes ~10 minutes (query expansion evaluation)
5. Cell 36 takes ~5 minutes (reranker evaluation)

## Screenshots
See the `screenshots/` folder for all required output screenshots.

## File Structure
```
CSAI422-Assignment4-RAG/
├── CSAI422_Assignment4_RAG.ipynb
├── README.md
└── screenshots/
    ├── 01_dataset_loading.png
    ├── 02_corpus_verification.png
    ├── 03_faiss_index.png
    ├── 04_baseline_metrics.png
    ├── 05_query_expansion.png
    ├── 06_hybrid_retrieval.png
    ├── 07_reranking_comparison.png
    ├── 08_full_system_comparison.png
    ├── 09_qa_examples.png
    ├── 10_self_reflection.png
    └── 11_final_comparison.png
```
