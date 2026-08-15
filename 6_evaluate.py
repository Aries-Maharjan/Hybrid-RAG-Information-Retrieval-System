"""
Step 6: Evaluate — NDCG@10, MRR@10, Recall@k, Precision@k, Latency, and Memory.

Comprehensive evaluation suite measuring:
    1. NDCG@10: Standard ranking metric.
    2. MRR@10: Mean Reciprocal Rank (position of first relevant answer).
    3. Recall@10 & Recall@50: Coverage of candidate retrieval pool.
    4. Precision@1 & Precision@5: Exact relevance precision.
    5. Latency: Stage-by-stage microsecond timing per query.
    6. Memory Footprint: RAM usage of indices and models.

Evaluates on 50 sampled queries by default (seed 42).
Exports results to data/eval_results_retrieval.json.

Usage:
    python 6_evaluate.py
"""

import math
import time
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.retrievers import ROOT, BM25Retriever, DenseRetriever, load_corpus
from utils.fusion import hybrid_candidates
from utils.reranker import rerank_with_cross_encoder

# Force dataset path to fiqa by default for human ground-truth benchmark
FIQA_DATA_DIR = ROOT / "data" / "fiqa"
RERANK_SAMPLE_SIZE = 50  # Set to None for full 648-query eval
SEED = 42


# --------------------------------------------------------------
# Metric Calculations
# --------------------------------------------------------------

def ndcg_at_k(predicted_ids: list[str], relevant: dict[str, int], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain at rank k."""
    dcg = sum(
        relevant.get(doc_id, 0) / math.log2(rank + 2)
        for rank, doc_id in enumerate(predicted_ids[:k])
    )
    ideal_rels = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(ideal_rels))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(predicted_ids: list[str], relevant: dict[str, int], k: int = 10) -> float:
    """Mean Reciprocal Rank (reciprocal of position of first relevant doc)."""
    for rank, doc_id in enumerate(predicted_ids[:k], 1):
        if relevant.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def recall_at_k(predicted_ids: list[str], relevant: dict[str, int], k: int) -> float:
    """Recall at cutoff k (fraction of all relevant docs retrieved)."""
    if not relevant:
        return 0.0
    relevant_retrieved = sum(1 for d in predicted_ids[:k] if relevant.get(d, 0) > 0)
    return relevant_retrieved / len(relevant)


def precision_at_k(predicted_ids: list[str], relevant: dict[str, int], k: int) -> float:
    """Precision at cutoff k (fraction of top-k docs that are relevant)."""
    if k <= 0:
        return 0.0
    relevant_retrieved = sum(1 for d in predicted_ids[:k] if relevant.get(d, 0) > 0)
    return relevant_retrieved / float(k)


# --------------------------------------------------------------
# Load queries + ground truth
# --------------------------------------------------------------

print("Loading FiQA evaluation data...")
queries = pd.read_parquet(FIQA_DATA_DIR / "queries.parquet")
qrels_df = pd.read_parquet(FIQA_DATA_DIR / "qrels.parquet")

qrels: dict[str, dict[str, int]] = defaultdict(dict)
for _, row in qrels_df.iterrows():
    qrels[str(row["query-id"])][str(row["corpus-id"])] = int(row["score"])

queries_with_qrels = queries[queries["_id"].astype(str).isin(qrels.keys())].copy()

if RERANK_SAMPLE_SIZE is not None:
    sample = queries_with_qrels.sample(n=RERANK_SAMPLE_SIZE, random_state=SEED)
else:
    sample = queries_with_qrels

print(f"  Evaluating on {len(sample)} queries (sampled from {len(queries_with_qrels)} test set)")


# --------------------------------------------------------------
# Load Retrievers & Measure Memory Footprint
# --------------------------------------------------------------

print("\nLoading retrievers and measuring memory footprint...")
bm25 = BM25Retriever()
dense = DenseRetriever()
corpus_by_id = load_corpus().set_index("_id")

# Estimate memory usage (in MB)
bm25_bytes = sum(f.stat().st_size for f in (ROOT / "indexes" / "bm25").glob("*") if f.is_file())
bm25_mem_mb = bm25_bytes / (1024 * 1024)

# Dense embedding matrix size in RAM
dense_matrix_bytes = dense._embeddings.nbytes
dense_mem_mb = dense_matrix_bytes / (1024 * 1024)

# Reranker & Bi-encoder model parameters estimate
models_mem_mb = 90.0 + 90.0  # all-MiniLM (~90MB) + ms-marco-MiniLM-L-6-v2 (~90MB)

memory_footprint = {
    "BM25 Index (Disk/RAM)": round(bm25_mem_mb, 2),
    "Dense Embeddings (RAM)": round(dense_mem_mb, 2),
    "Neural Model Weights": round(models_mem_mb, 2),
    "Total Memory Required": round(bm25_mem_mb + dense_mem_mb + models_mem_mb, 2),
}

for k_mem, v_mem in memory_footprint.items():
    print(f"  {k_mem:<25}: {v_mem:>8.2f} MB")


# --------------------------------------------------------------
# Execution & Latency Loop
# --------------------------------------------------------------

methods = ["BM25", "Dense", "Hybrid (RRF)", "Hybrid + Rerank"]
metrics = ["NDCG@10", "MRR@10", "Recall@10", "Recall@50", "Precision@1", "Precision@5"]

results: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in methods}
latencies: dict[str, list[float]] = defaultdict(list)

print(f"\nEvaluating all 4 stages across {len(sample)} queries...")

for _, row in tqdm(sample.iterrows(), total=len(sample), desc="Evaluating"):
    query_id = str(row["_id"])
    query_text = row["text"]
    relevant = qrels[query_id]

    # Stage 1: BM25
    t0 = time.perf_counter()
    bm25_res = bm25.search(query_text, k=50)
    t_bm25 = (time.perf_counter() - t0) * 1000.0
    bm25_ids = [d for d, _ in bm25_res]
    latencies["BM25"].append(t_bm25)

    results["BM25"]["NDCG@10"].append(ndcg_at_k(bm25_ids, relevant, 10))
    results["BM25"]["MRR@10"].append(mrr_at_k(bm25_ids, relevant, 10))
    results["BM25"]["Recall@10"].append(recall_at_k(bm25_ids, relevant, 10))
    results["BM25"]["Recall@50"].append(recall_at_k(bm25_ids, relevant, 50))
    results["BM25"]["Precision@1"].append(precision_at_k(bm25_ids, relevant, 1))
    results["BM25"]["Precision@5"].append(precision_at_k(bm25_ids, relevant, 5))

    # Stage 2: Dense
    t0 = time.perf_counter()
    dense_res = dense.search(query_text, k=50)
    t_dense = (time.perf_counter() - t0) * 1000.0
    dense_ids = [d for d, _ in dense_res]
    latencies["Dense"].append(t_dense)

    results["Dense"]["NDCG@10"].append(ndcg_at_k(dense_ids, relevant, 10))
    results["Dense"]["MRR@10"].append(mrr_at_k(dense_ids, relevant, 10))
    results["Dense"]["Recall@10"].append(recall_at_k(dense_ids, relevant, 10))
    results["Dense"]["Recall@50"].append(recall_at_k(dense_ids, relevant, 50))
    results["Dense"]["Precision@1"].append(precision_at_k(dense_ids, relevant, 1))
    results["Dense"]["Precision@5"].append(precision_at_k(dense_ids, relevant, 5))

    # Stage 3: Hybrid (RRF)
    t0 = time.perf_counter()
    rrf_candidates = hybrid_candidates(query_text, bm25, dense, candidate_k=50)
    t_rrf = (time.perf_counter() - t0) * 1000.0
    rrf_ids = [d for d, _ in rrf_candidates]
    latencies["Hybrid (RRF)"].append(t_bm25 + t_dense + t_rrf)

    results["Hybrid (RRF)"]["NDCG@10"].append(ndcg_at_k(rrf_ids, relevant, 10))
    results["Hybrid (RRF)"]["MRR@10"].append(mrr_at_k(rrf_ids, relevant, 10))
    results["Hybrid (RRF)"]["Recall@10"].append(recall_at_k(rrf_ids, relevant, 10))
    results["Hybrid (RRF)"]["Recall@50"].append(recall_at_k(rrf_ids, relevant, 50))
    results["Hybrid (RRF)"]["Precision@1"].append(precision_at_k(rrf_ids, relevant, 1))
    results["Hybrid (RRF)"]["Precision@5"].append(precision_at_k(rrf_ids, relevant, 5))

    # Stage 4: Hybrid + Rerank
    t0 = time.perf_counter()
    reranked_res = rerank_with_cross_encoder(query_text, rrf_ids, corpus_by_id, k=10)
    t_rerank = (time.perf_counter() - t0) * 1000.0
    reranked_ids = [d for d, _ in reranked_res]
    total_rerank_latency = t_bm25 + t_dense + t_rrf + t_rerank
    latencies["Hybrid + Rerank"].append(total_rerank_latency)

    results["Hybrid + Rerank"]["NDCG@10"].append(ndcg_at_k(reranked_ids, relevant, 10))
    results["Hybrid + Rerank"]["MRR@10"].append(mrr_at_k(reranked_ids, relevant, 10))
    results["Hybrid + Rerank"]["Recall@10"].append(recall_at_k(reranked_ids, relevant, 10))
    results["Hybrid + Rerank"]["Recall@50"].append(recall_at_k(rrf_ids, relevant, 50))
    results["Hybrid + Rerank"]["Precision@1"].append(precision_at_k(reranked_ids, relevant, 1))
    results["Hybrid + Rerank"]["Precision@5"].append(precision_at_k(reranked_ids, relevant, 5))


# --------------------------------------------------------------
# Summary Table & JSON Export
# --------------------------------------------------------------

summary_table = {}

print(f"\n{'=' * 95}")
print(f"RETRIEVAL EVALUATION RESULTS (FiQA-2018, N={len(sample)} sampled queries)")
print(f"{'=' * 95}")
print(f"{'Method':<18} {'NDCG@10':>8} {'MRR@10':>8} {'Recall@10':>10} {'Recall@50':>10} {'P@1':>7} {'P@5':>7} {'Latency':>10}")
print(f"{'-' * 95}")

for m in methods:
    m_summary = {}
    row_str = f"{m:<18}"
    for metric_name in metrics:
        val = float(np.mean(results[m][metric_name]) * 100.0)
        m_summary[metric_name] = round(val, 2)
        row_str += f" {val:>8.2f}"
    
    avg_lat = float(np.mean(latencies[m]))
    m_summary["Latency_ms"] = round(avg_lat, 2)
    row_str += f" {avg_lat:>8.1f}ms"
    summary_table[m] = m_summary
    print(row_str)

print(f"{'=' * 95}\n")

output_payload = {
    "sample_size": len(sample),
    "seed": SEED,
    "metrics": summary_table,
    "memory_footprint_mb": memory_footprint,
}

json_path = ROOT / "data" / "eval_results_retrieval.json"
json_path.parent.mkdir(exist_ok=True, parents=True)
with open(json_path, "w") as f:
    json.dump(output_payload, f, indent=2)

print(f"[OK] Summary saved to: {json_path}")

