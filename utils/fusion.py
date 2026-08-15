"""
Reciprocal Rank Fusion (RRF) — combine multiple ranked lists into one.

RRF fuses RANKINGS, not scores. BM25 scores are unbounded, cosine similarities
sit in [0, 1], and naive averaging breaks. RRF sidesteps the whole problem:

    rrf_score(d) = sum over each retriever r of 1 / (k + rank_r(d))

k=60 is the canonical smoothing constant from Cormack et al., SIGIR 2009.
Used by Elasticsearch, Microsoft Research, and most production teams unchanged.

More info: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
"""

from collections import defaultdict
from utils.retrievers import BM25Retriever, DenseRetriever


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60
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


def hybrid_candidates(
    query: str,
    bm25: BM25Retriever,
    dense: DenseRetriever,
    candidate_k: int = 50,
) -> list[tuple[str, float]]:
    """Fetch top candidate_k from each retriever, fuse with RRF.

    Over-fetching before fusion is critical: a doc that one retriever
    ranked #25 but the other ranked #2 should make the fused list.
    """
    bm25_ids = [doc_id for doc_id, _ in bm25.search(query, k=candidate_k)]
    dense_ids = [doc_id for doc_id, _ in dense.search(query, k=candidate_k)]
    return reciprocal_rank_fusion([bm25_ids, dense_ids])[:candidate_k]
