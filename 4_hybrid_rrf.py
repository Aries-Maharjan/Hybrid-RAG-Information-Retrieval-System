"""
Step 4: Reciprocal Rank Fusion (RRF) — combine BM25 + dense retrieval.

The naive idea is 'average the scores', but BM25 scores are unbounded and
cosine similarities sit in [0, 1]. Averaging lets BM25 dominate by ~25x.

RRF throws away scores entirely and fuses RANKINGS:

    rrf_score(d) = sum over each retriever r of 1 / (k + rank_r(d))

k=60 is the canonical smoothing constant from Cormack et al., SIGIR 2009.

The magic: a document appearing in both ranked lists beats a document that
leads only one. Cross-list agreement is the signal RRF rewards.

More info: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf

Usage:
    python 4_hybrid_rrf.py
"""

from collections import defaultdict
from utils.retrievers import BM25Retriever, DenseRetriever, load_corpus

K_RRF = 60


# --------------------------------------------------------------
# Step 1: The fusion function (built inline to show the logic)
# --------------------------------------------------------------


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = K_RRF
) -> list[tuple[str, float]]:
    """Fuse multiple ranked lists of doc_ids into one ranked list.

    Args:
        rankings: Each inner list is a ranking of doc_ids (best first).
        k: Smoothing constant. Default 60 (canonical).

    Returns:
        Sorted list of (doc_id, rrf_score) pairs, highest score first.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


# --------------------------------------------------------------
# Step 2: Load both retrievers
# --------------------------------------------------------------

print("Loading BM25 and dense retrievers...")
bm25 = BM25Retriever()
dense = DenseRetriever()
corpus = load_corpus()
print("  Done.\n")


# --------------------------------------------------------------
# Step 3: Hybrid search — fetch top-50 from each, fuse, return top-k
# --------------------------------------------------------------


def search_hybrid(
    query: str, k: int = 10, candidate_k: int = 50
) -> list[tuple[str, float]]:
    """Retrieve top candidate_k from each retriever, fuse, return top k.

    Over-fetching before fusion is critical: a doc that one retriever
    ranked #25 but the other ranked #2 should make the fused list.
    Too small a pool loses these cross-retriever gems.
    """
    bm25_ids = [doc_id for doc_id, _ in bm25.search(query, k=candidate_k)]
    dense_ids = [doc_id for doc_id, _ in dense.search(query, k=candidate_k)]
    return reciprocal_rank_fusion([bm25_ids, dense_ids])[:k]


# --------------------------------------------------------------
# Step 4: Compare all three methods side by side
# --------------------------------------------------------------


def show(label: str, results: list[tuple[str, float]]) -> None:
    """Pretty-print a ranked list of results."""
    print(f"\n  {label}")
    print(f"  {'Rank':<6} {'Score':>8}  {'Doc ID':<10} {'Text (first 70 chars)'}")
    print(f"  {'-' * 65}")
    for i, (doc_id, score) in enumerate(results[:5], 1):
        text = corpus.loc[corpus["_id"] == doc_id, "text"].iloc[0]
        print(f"    {i:<4} {score:>8.4f}  {doc_id:<10} {text[:70]}")


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"Query: '{query}'")

    show("BM25 only", bm25.search(query, k=5))
    show("Dense only", dense.search(query, k=5))
    show("Hybrid (RRF k=60)", search_hybrid(query, k=5))

    # Show overlap analysis
    bm25_top50 = set(d for d, _ in bm25.search(query, k=50))
    dense_top50 = set(d for d, _ in dense.search(query, k=50))
    overlap = bm25_top50 & dense_top50
    print(f"\n  Overlap in top-50: {len(overlap)} docs appear in both lists")
    print(f"  BM25-only:        {len(bm25_top50 - dense_top50)} docs")
    print(f"  Dense-only:       {len(dense_top50 - bm25_top50)} docs")
    print(f"  Total candidates: {len(bm25_top50 | dense_top50)} unique docs")

    print("\n-> Next step: Run 5_rerank.py to rerank with a cross-encoder.")
