"""
Step 5: Rerank with a local cross-encoder (free, no API key).

A bi-encoder (the dense retriever from step 3) embeds the query and document
separately, then compares with cosine similarity. A cross-encoder feeds the
query and document INTO the same model and returns a single relevance score
with full joint attention. Cross-encoders are slower per call, but the joint
attention catches subtleties that two independent embeddings miss:
    - Negation ("NOT eligible for" vs "eligible for")
    - Qualifiers ("only if married filing jointly")
    - Subtle relevance signals

We use BAAI/bge-reranker-v2-m3 -- the strongest open-weight reranker (~568 MB).
Runs on CPU. No API key required.

Usage:
    python 5_rerank.py
"""

import torch
# Limit PyTorch CPU thread count to 1 to avoid thread contention.
torch.set_num_threads(1)

from sentence_transformers import CrossEncoder

from utils.fusion import hybrid_candidates
from utils.retrievers import BM25Retriever, DenseRetriever, load_corpus

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# --------------------------------------------------------------
# Step 1: Load retrievers, corpus, and reranker
# --------------------------------------------------------------

print("Loading retrievers...")
bm25 = BM25Retriever()
dense = DenseRetriever()
corpus_by_id = load_corpus().set_index("_id")
print("  Done.")

print(f"Loading reranker: {RERANK_MODEL_NAME}")
print("  (First run downloads ~568 MB, cached after.)")
reranker = CrossEncoder(RERANK_MODEL_NAME)
print("  Done.\n")


# --------------------------------------------------------------
# Step 2: Rerank with a cross-encoder
# --------------------------------------------------------------


def search_reranked(
    query: str, k: int = 10, candidate_k: int = 50
) -> list[tuple[str, float]]:
    """Full pipeline: BM25 + Dense -> RRF -> local rerank -> top-k.

    1. Fetch top candidate_k from each retriever (BM25 + Dense)
    2. Fuse with RRF (ranks, not scores)
    3. Send the top candidate_k fused results to cross-encoder
    4. Return top-k reranked results with relevance scores
    """
    candidates = hybrid_candidates(query, bm25, dense, candidate_k=candidate_k)
    candidate_ids = [doc_id for doc_id, _ in candidates]
    candidate_texts = [corpus_by_id.loc[d, "text"][:1000] for d in candidate_ids]

    # Cross-encoder scores each (query, document) pair jointly.
    pairs = [(query, doc) for doc in candidate_texts]
    scores = reranker.predict(pairs)

    # Pair scores with IDs, sort descending, return top-k.
    scored = list(zip(candidate_ids, [float(s) for s in scores]))
    scored.sort(key=lambda x: -x[1])
    return scored[:k]


# --------------------------------------------------------------
# Step 3: Compare hybrid vs hybrid + rerank
# --------------------------------------------------------------


def show(label: str, results: list[tuple[str, float]]) -> None:
    """Pretty-print a ranked list of results."""
    print(f"\n  {label}")
    print(f"  {'Rank':<6} {'Score':>8}  {'Doc ID':<10} {'Text (first 70 chars)'}")
    print(f"  {'-' * 65}")
    for i, (doc_id, score) in enumerate(results[:5], 1):
        text = corpus_by_id.loc[doc_id, "text"]
        print(f"    {i:<4} {score:>8.4f}  {doc_id:<10} {text[:70]}")


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"Query: '{query}'")

    # Show hybrid (RRF) for comparison
    hybrid_results = hybrid_candidates(query, bm25, dense, candidate_k=50)[:5]
    show("Hybrid (RRF) only", hybrid_results)

    # Show reranked results
    reranked_results = search_reranked(query, k=5)
    show("Hybrid + BGE reranker-v2-m3", reranked_results)

    # Highlight re-ordering
    hybrid_ids = [d for d, _ in hybrid_results]
    reranked_ids = [d for d, _ in reranked_results[:5]]
    new_in_top5 = [d for d in reranked_ids if d not in hybrid_ids]
    if new_in_top5:
        print(f"\n  Reranker promoted {len(new_in_top5)} doc(s) into top-5 "
              f"that RRF alone did not have there: {new_in_top5}")

    print("\n-> Next step: Run 6_evaluate.py for NDCG@10 across all methods.")
