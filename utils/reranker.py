"""
Cross-encoder reranking with BAAI/bge-reranker-v2-m3 (free, local).

A bi-encoder (the dense retriever) embeds query and document separately.
A cross-encoder feeds both into one model and returns a relevance score
with full joint attention. Slower per call, much higher accuracy.

We run it only on the top-50 RRF candidates and return the top-10.

Model: BAAI/bge-reranker-v2-m3 (~568 MB, strongest open-weight reranker).
No API key required.
"""

import pandas as pd
import os
import torch
# Use available CPU logical cores for fast multi-threaded reranking.
torch.set_num_threads(os.cpu_count() or 8)

from sentence_transformers import CrossEncoder

from utils.fusion import hybrid_candidates
from utils.retrievers import BM25Retriever, DenseRetriever

# Free, local reranker -- no API key required.
# cross-encoder/ms-marco-MiniLM-L-6-v2: ~90MB download (one-time).
# Extremely fast on CPU (scores 50 candidates in under 7 seconds).
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Lazy-loaded singleton.
_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    """Return the shared reranker model, loading it on first call."""
    global _reranker
    if _reranker is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading reranker model: {RERANK_MODEL_NAME} on {device.upper()} ...")
        _reranker = CrossEncoder(RERANK_MODEL_NAME, device=device)
        print("  Done.")
    return _reranker


def rerank_with_cross_encoder(
    query: str,
    candidate_ids: list[str],
    corpus_by_id: pd.DataFrame,
    k: int = 10,
) -> list[tuple[str, float]]:
    """Rerank a list of candidate doc_ids using a local cross-encoder.

    Args:
        query: The user query.
        candidate_ids: Doc IDs to rerank (from RRF fusion).
        corpus_by_id: DataFrame indexed by _id with a 'text' column.
        k: Number of top results to return.

    Returns:
        Sorted list of (doc_id, relevance_score) pairs.
    """
    if not candidate_ids:
        return []

    reranker = get_reranker()
    documents = [corpus_by_id.loc[d, "text"][:1000] for d in candidate_ids]

    # CrossEncoder.rank() takes query + documents and returns ranked results.
    pairs = [(query, doc) for doc in documents]
    scores = reranker.predict(pairs)

    # Pair scores with IDs, sort descending, return top-k.
    scored = list(zip(candidate_ids, [float(s) for s in scores]))
    scored.sort(key=lambda x: -x[1])
    return scored[:k]


# Keep the old name as an alias for backward compatibility with 6_evaluate.py
rerank_with_cohere = rerank_with_cross_encoder


def search_reranked(
    query: str,
    bm25: BM25Retriever,
    dense: DenseRetriever,
    corpus_by_id: pd.DataFrame,
    k: int = 10,
    candidate_k: int = 50,
) -> list[tuple[str, float]]:
    """Full pipeline: BM25 + Dense -> RRF -> local rerank -> top-k.

    This is the complete hybrid retrieval function that chains all stages.
    """
    candidates = hybrid_candidates(query, bm25, dense, candidate_k=candidate_k)
    candidate_ids = [doc_id for doc_id, _ in candidates]
    return rerank_with_cross_encoder(query, candidate_ids, corpus_by_id, k=k)
