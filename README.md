# Hybrid RAG Information Retrieval System with Reciprocal Rank Fusion & Neural Reranking

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Framework: PyTorch & Sentence-Transformers](https://img.shields.io/badge/ML-PyTorch%20%7C%20SentenceTransformers-red.svg)](https://www.sentence-transformers.net/)
[![LLM: Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini%203.5-green.svg)](https://aistudio.google.com/)

A production-grade, lightweight, multi-stage **Hybrid Retrieval-Augmented Generation (RAG)** pipeline designed for financial question answering and enterprise knowledge retrieval. This repository implements sparse keyword search (BM25), dense semantic vector search, Reciprocal Rank Fusion (RRF), cross-encoder neural reranking, grounded LLM generation, and automated LLM-as-a-judge evaluation.

---

## Key Highlights

- **Supplementary Reproducibility Package**: Full reproducibility documentation with deterministic sampling procedure (Seed 42, $N=50$), query identifier manifests, exact preprocessing snippets, and execution guides are available in [`SUPPLEMENTARY_REPRODUCIBILITY_PACKAGE.md`](SUPPLEMENTARY_REPRODUCIBILITY_PACKAGE.md).
- **Multi-Stage Hybrid Pipeline**: Combines lexical exact matching (**BM25 via `bm25s`**) and dense semantic similarity (**`all-MiniLM-L6-v2`**), fused seamlessly with **Reciprocal Rank Fusion (RRF, $k=60$)**, and rescored using a local **Cross-Encoder Reranker (`ms-marco-MiniLM-L-6-v2`)**.
- **Lightweight Hardware Footprint**: Operates completely in **~296 MB RAM** on standard CPU hardware with zero external vector database infrastructure required.
- **Grounded LLM Generation**: Integrates Google Gemini (`gemini-3.5-flash-lite`) with strict prompt rules requiring inline passage citations (`[doc_id]`) and explicit refusal instructions when context is insufficient.
- **Rigorous Multi-Metric Evaluation**: Evaluates retrieval across **NDCG@10**, **MRR@10**, **Recall@10/50**, **Precision@1/5**, per-stage query latency (ms), RAM usage (MB), and generation **Faithfulness (97.50%)** and **Answer Relevance (66.80%)**.
- **Synthetic Data Generation & Publication Visuals**: Includes end-to-end synthetic query set generation scripts and Matplotlib/Seaborn visualization scripts for publication-ready figures.

---

## Pipeline Architecture

```mermaid
flowchart TD
    Q[User Query] --> BM25[1. Sparse BM25 Search\nbm25s]
    Q --> Dense[2. Dense Vector Search\nall-MiniLM-L6-v2]
    
    BM25 -->|Top-50 Candidates| RRF[3. Reciprocal Rank Fusion\nRRF k=60]
    Dense -->|Top-50 Candidates| RRF
    
    RRF -->|Top Fused Candidates| Reranker[4. Cross-Encoder Reranker\nms-marco-MiniLM-L-6-v2]
    
    Reranker -->|Top-5 Reranked Context| LLM[5. Grounded LLM Generation\nGoogle Gemini 3.5 Flash-Lite]
    LLM --> Answer[Cited Answer + Sources]
```

---

## Empirical Benchmark Results

### 1. Retrieval Performance (FiQA-2018 Benchmark vs. Synthetic)

Evaluated on the **FiQA-2018 financial benchmark** ($N=50$ test queries, seed 42) and an automated **Synthetic benchmark** ($N=100$ LLM-generated pairs):

| Method | NDCG@10 (FiQA) | MRR@10 (FiQA) | Recall@10 (FiQA) | Recall@50 (FiQA) | P@1 (FiQA) | Latency (ms) | NDCG@10 (Synthetic) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Sparse)** | 28.01 | 36.98 | 30.82% | 42.38% | 32.00% | **2.3 ms** | 67.84 |
| **Dense (`all-MiniLM-L6-v2`)** | **35.92** | **42.28** | **44.29%** | **66.81%** | 32.00% | 25.8 ms | 66.80 |
| **Hybrid RRF ($k=60$)** | 34.79 | 42.09 | 39.95% | 61.14% | **36.00%** | 50.6 ms | 74.94 |
| **Hybrid + Rerank (`ms-marco`)** | 33.00 | 41.20 | 39.53% | 61.14% | 32.00% | 296.6 ms | **77.20** |

### 2. System Resource & Memory Footprint

| Component | Asset Type | Memory Footprint (RAM) |
| :--- | :--- | :---: |
| **BM25 Inverted Index** | Disk/RAM Index Structure | 31.50 MB |
| **Dense Vectors Matrix** | 57,638 docs $\times$ 384 dims (float32) | 84.43 MB |
| **Neural Model Weights** | Embedding & Cross-Encoder Parameters | 180.00 MB |
| **Total System RAM** | Complete Local System Footprint | **295.93 MB** |

### 3. RAG Generation Quality (LLM-as-a-Judge)

| Quality Metric | Score (%) | Description |
| :--- | :---: | :--- |
| **Faithfulness (Groundedness)** | **97.50%** | Claims in generated answers strictly supported by context passages. |
| **Answer Relevance** | **66.80%** | Directness and completeness in answering user query. |

---

## Repository Structure

```
├── 1_explore_data.py            # Step 1: Inspect FiQA corpus, queries, and qrels
├── 2_build_bm25.py              # Step 2: Tokenize and build sparse BM25 index via bm25s
├── 3_embed_corpus.py            # Step 3: Embed corpus into dense vector index (all-MiniLM-L6-v2)
├── 4_hybrid_rrf.py              # Step 4: Combine BM25 & Dense with Reciprocal Rank Fusion (k=60)
├── 5_rerank.py                  # Step 5: Cross-Encoder neural reranking on top candidates
├── 6_evaluate.py                # Step 6: Benchmark NDCG@10, MRR, Recall, Precision, Latency, RAM
├── 7_generate.py                # Step 7: Grounded LLM Q&A generation via Google Gemini
├── 8_synthetic_eval.py          # Step 8: Generate synthetic BEIR benchmark & LLM-as-judge qrels
├── 9_rag_generation_eval.py     # Step 9: Measure Faithfulness & Answer Relevance metrics
├── generate_eval_figures.py     # Generate publication PNG figures from evaluation results
├── evaluation_metrics_report.md # Comprehensive metrics report & LaTeX paper integration
├── requirements.txt             # Python dependencies
├── data/
│   ├── download_fiqa.py         # One-time script to fetch FiQA dataset from HuggingFace
│   ├── eval_results_retrieval.json # Saved retrieval evaluation metrics
│   └── eval_results_generation.json# Saved generation quality metrics
├── figures/                     # Publication evaluation plots (PNG)
└── utils/                       # Core modular utility package
    ├── fusion.py                # Reciprocal Rank Fusion implementation
    ├── reranker.py              # Cross-Encoder model loader and rescoring logic
    └── retrievers.py            # BM25Retriever and DenseRetriever abstractions
```

---

## Installation & Quickstart

### 1. Prerequisites
- Python 3.10 or higher
- PyTorch 2.0+

### 2. Environment Setup

Clone the repository and install required dependencies:

```bash
# Clone repository
git clone https://github.com/Aries-Maharjan/Hybrid-RAG-Information-Retrieval-System.git
cd Hybrid-RAG-Information-Retrieval-System

# Install dependencies
pip install -r requirements.txt
```

### 3. API Key Configuration (Optional for Generation)

Retrieval indexing and evaluation (Steps 1–6) run **100% locally and free**. To enable LLM generation (Steps 7–9), get a free API key from [Google AI Studio](https://aistudio.google.com/apikey) and create a `.env` file:

```env
GOOGLE_API_KEY=your-actual-api-key-here
```

---

## Step-by-Step Usage Guide

### Step 1: Download & Explore Dataset
```bash
python data/download_fiqa.py
python 1_explore_data.py
```

### Step 2: Build BM25 & Dense Vector Indexes
```bash
python 2_build_bm25.py
python 3_embed_corpus.py
```

### Step 3: Run Hybrid Fusion & Reranking Demos
```bash
python 4_hybrid_rrf.py
python 5_rerank.py
```

### Step 4: Run Evaluation Suite
```bash
python 6_evaluate.py
python 9_rag_generation_eval.py
```

### Step 5: Generate Publication Figures
```bash
python generate_eval_figures.py
```
This generates 7 publication figures in the `figures/` directory covering NDCG comparisons, stage latency, memory footprint, and generation quality.

### Step 6: Interactive RAG Generation
Run interactive question-answering in terminal:
```bash
python 7_generate.py --interactive
```

---

## Authors & Citation

- **Aries Maharjan** ([@Aries-Maharjan](https://github.com/Aries-Maharjan))
- **Kshitiz Adhikari** ([@KshitizAdkr](https://github.com/KshitizAdkr))


```bibtex
@inproceedings{maharjan2026hybridrag,
  title={A Hybrid RAG Retrieval System Using RRF and Neural Re-ranker for FinanceQA},
  author={Maharjan, Aries and Adhikari, Kshitiz},
  booktitle={Proceedings of IEEE Conference on Information Retrieval & AI},
  year={2026}
}
```

---

## License

Distributed under the MIT License. See `LICENSE` for details.
