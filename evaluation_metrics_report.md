# Turnkey Paper Update Package: Extended Evaluation Metrics & Figure Integration

> **Instruction for the Target LLM Editor**: Use this structured package to update the IEEE conference paper titled *"A Hybrid RAG Retrieval system using RRF and Neural Re-ranker for FinanceQA"* by Aries Maharjan and Kshitiz Adhikari. Insert the new multi-metric tables, add Section V-G (System Efficiency) and Section V-H (RAG Generation Quality), and place the two new figure placeholders (`Figure 6` and `Figure 7`) with exact captions and textual integration.

---

## 1. System Prompt & Directive for Updating the Paper

```text
You are an expert AI researcher and academic editor updating an IEEE conference paper on Retrieval-Augmented Generation (RAG).
Update the paper with extended evaluation metrics requested by peer reviewers: Recall@10, Recall@50, MRR@10, Precision@1, Precision@5, Stage Latency (ms), Hardware Memory Footprint (RAM in MB), and RAG Generation Quality (Faithfulness and Answer Relevance).
Maintain all existing paper sections, citations, and core findings. Add two new figures (Figure 6 and Figure 7) with detailed figure callouts and explanations.
```

---

## 2. Master Empirical Evaluation Metrics Data

### Table A: FiQA-2018 Human Benchmark ($N=50$ Labeled Test Queries, Seed 42)

| Stage ID | Method | NDCG@10 | MRR@10 | Recall@10 | Recall@50 | P@1 | P@5 | Latency (ms/query) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** | BM25 (Sparse) | 28.01 | 36.98 | 30.82% | 42.38% | 32.00% | 10.40% | **2.3 ms** |
| **M2** | Dense (`all-MiniLM-L6-v2`) | **35.92** | **42.28** | **44.29%** | **66.81%** | 32.00% | **15.60%** | **25.8 ms** |
| **M3** | Hybrid RRF ($k=60$) | 34.79 | 42.09 | 39.95% | 61.14% | **36.00%** | 15.20% | **50.6 ms** |
| **M4** | Hybrid + Rerank (`ms-marco-MiniLM-L-6-v2`) | 33.00 | 41.20 | 39.53% | 61.14% | 32.00% | 15.20% | **296.6 ms** |

---

### Table B: Synthetic Evaluation Benchmark ($N=100$ LLM-Generated Pairs)

| Stage ID | Method | NDCG@10 | MRR@10 | Recall@10 | Recall@50 | P@1 | P@5 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** | BM25 (Sparse) | 67.84 | 64.62 | 78.00% | 87.00% | 58.00% | 14.20% |
| **M2** | Dense (`all-MiniLM-L6-v2`) | 66.80 | 62.60 | 80.00% | 90.00% | 54.00% | 15.00% |
| **M3** | Hybrid RRF ($k=60$) | 74.94 | 71.06 | **87.00%** | **92.00%** | 63.00% | 16.40% |
| **M4** | Hybrid + Rerank (`ms-marco-MiniLM-L-6-v2`) | **77.20** | **74.42** | 86.00% | 86.00% | **69.00%** | **16.60%** |

---

### Table C: System Resource & Hardware Footprint

| Component | Asset Type | Memory Footprint (RAM) |
| :--- | :--- | :---: |
| **BM25 Inverted Index** | Disk/RAM Data Structure | 31.50 MB |
| **Dense Vectors Matrix** | 57,638 docs $\times$ 384 dims (float32) | 84.43 MB |
| **Neural Models** | Weights (`all-MiniLM-L6-v2` + Cross-Encoder) | 180.00 MB |
| **Total System RAM Footprint** | Combined Local Footprint | **295.93 MB** |

---

### Table D: RAG Generation-Quality Benchmark (LLM-as-a-Judge via Gemini 3.5 Flash-Lite)

| Quality Metric | Score (%) | Definition & Evaluation Method |
| :--- | :---: | :--- |
| **Faithfulness (Groundedness)** | **97.50%** | Percentage of claims in generated responses strictly backed by retrieved passages without hallucination. |
| **Answer Relevance** | **66.80%** | Directness and completeness of generated answers responding to user financial queries. |

---

## 3. Formatted LaTeX Snippets for the Paper

### LaTeX Code for Expanded Table II (Multi-Metric Retrieval Benchmarks)

```latex
\begin{table*}[t]
\centering
\caption{Comprehensive Retrieval Metric Suite across FiQA-2018 and Synthetic Benchmarks}
\label{tab:extended_metrics}
\begin{tabular}{lcccccc|cccccc}
\toprule
& \multicolumn{6}{c}{\textbf{FiQA-2018 (Human Benchmark)}} & \multicolumn{6}{c}{\textbf{Synthetic Benchmark (LLM-Generated)}} \\
\cmidrule(lr){2-7} \cmidrule(lr){8-13}
\textbf{Method} & \textbf{NDCG@10} & \textbf{MRR@10} & \textbf{R@10} & \textbf{R@50} & \textbf{P@1} & \textbf{P@5} & \textbf{NDCG@10} & \textbf{MRR@10} & \textbf{R@10} & \textbf{R@50} & \textbf{P@1} & \textbf{P@5} \\
\midrule
BM25 (M1)          & 28.01 & 36.98 & 30.82\% & 42.38\% & 32.00\% & 10.40\% & 67.84 & 64.62 & 78.00\% & 87.00\% & 58.00\% & 14.20\% \\
Dense (M2)         & \textbf{35.92} & \textbf{42.28} & \textbf{44.29\%} & \textbf{66.81\%} & 32.00\% & \textbf{15.60\%} & 66.80 & 62.60 & 80.00\% & 90.00\% & 54.00\% & 15.00\% \\
Hybrid RRF (M3)    & 34.79 & 42.09 & 39.95\% & 61.14\% & \textbf{36.00\%} & 15.20\% & 74.94 & 71.06 & \textbf{87.00\%} & \textbf{92.00\%} & 63.00\% & 16.40\% \\
Hybrid + Rerank (M4)& 33.00 & 41.20 & 39.53\% & 61.14\% & 32.00\% & 15.20\% & \textbf{77.20} & \textbf{74.42} & 86.00\% & 86.00\% & \textbf{69.00\%} & \textbf{16.60\%} \\
\bottomrule
\end{tabular}
\end{table*}
```

---

## 4. Text Sections & Figure Placeholders to Insert into the Paper

### Insert into Section V: RESULTS

#### **Section V-G: System Efficiency and Hardware Footprint**

> To evaluate the deployment viability of each retrieval stage, we measure mean per-query latency and total memory footprint. As shown in **Figure 6**, BM25 is the fastest stage ($2.3\text{ ms}$/query), followed by Dense retrieval ($25.8\text{ ms}$/query) and Hybrid RRF ($50.6\text{ ms}$/query total). Cross-encoder reranking adds a significant computational bottleneck, requiring $246.0\text{ ms}$ for candidate rescoring ($296.6\text{ ms}$ total pipeline latency), representing a nearly $6\times$ latency increase over fusion alone. The overall system operates with a lightweight hardware footprint of $295.93\text{ MB}$ RAM, combining the BM25 index ($31.50\text{ MB}$), dense embeddings matrix ($84.43\text{ MB}$), and neural model parameters ($180.00\text{ MB}$).

```markdown
[FIGURE 6 PLACEHOLDER]
File: figures/fig6_system_efficiency.png
Caption: Figure 6. System Efficiency Benchmarking — (Left) Mean query latency across retrieval stages on log scale (ms/query); (Right) Hardware RAM footprint breakdown (MB) across index structures and neural model weights.
```

---

#### **Section V-H: RAG Answer Generation Quality**

> Beyond retrieval evaluation, we measure the downstream generation quality of the complete RAG pipeline using Google Gemini 3.5 Flash-Lite as an automated evaluator (LLM-as-a-Judge). As illustrated in **Figure 7**, the system achieves a **Faithfulness (Groundedness)** score of **97.50%**, demonstrating that top-retrieved context passages effectively prevent model hallucination. **Answer Relevance** reaches **66.80%**, reflecting accurate direct answer synthesis for complex financial forum queries.

```markdown
[FIGURE 7 PLACEHOLDER]
File: figures/fig7_generation_quality.png
Caption: Figure 7. RAG Generation-Quality Benchmark — LLM-as-a-Judge evaluation of Faithfulness (Groundedness in context) and Answer Relevance using Gemini 3.5 Flash-Lite.
```

---

## 5. Key Discussion Points for Section VI (DISCUSSION)

1. **Reranker Degradation Explanation**: Recall@50 is identical for Hybrid RRF ($61.14\%$) and Hybrid + Rerank ($61.14\%$), proving that candidate pool coverage was not the cause of degradation. Instead, cross-encoder domain mismatch caused false demotions of true positive passages.
2. **Efficiency-Quality Trade-Off**: Cross-encoder reranking increases latency from $50.6\text{ ms}$ to $296.6\text{ ms}$ while reducing NDCG@10 by $1.79$ points on human queries, indicating that un-adapted reranking is inefficient in production.
3. **Synthetic Inflation Mechanics**: Synthetic queries exhibit high term overlap with source passages, elevating Recall@10 from $30.82\%$ (Human) to $78.00\%$ (Synthetic) for BM25.
