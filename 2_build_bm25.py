"""
Step 2: Build the BM25 sparse index.

BM25 is keyword-based: it scores documents by term frequency, weighted
against how rare each term is across the corpus. No model, no embeddings,
no GPU. It nails exact terms and rare words. It loses on paraphrase.

We use bm25s — a pure-Python implementation that is ~500x faster than the
older rank_bm25 and has built-in save/load with optional memory mapping.

How it works:
    1. bm25s.tokenize() — lowercase, strip punctuation, drop English stopwords
    2. BM25.index()     — build an inverted index as a sparse scipy matrix
    3. BM25.save()      — persist to disk (no re-indexing unless corpus changes)

More info: https://github.com/xhluca/bm25s

Usage:
    python 2_build_bm25.py
"""

from pathlib import Path

import bm25s
import pandas as pd

DATA_DIR = Path(__file__).parent / "data" / "fiqa"
INDEX_DIR = Path(__file__).parent / "indexes" / "bm25"


from utils.retrievers import load_corpus

# --------------------------------------------------------------
# Step 1: Load the corpus
# --------------------------------------------------------------

# FiQA docs are forum posts; the 'title' column is empty for every row,
# so we index on 'text' directly.
corpus = load_corpus()
doc_ids = corpus["_id"].tolist()
doc_texts = corpus["text"].tolist()

print(f"Corpus loaded: {len(doc_texts)} documents")


# --------------------------------------------------------------
# Step 2: Tokenize and build the index
# --------------------------------------------------------------

print("Tokenizing with stopwords='en'...")

# bm25s.tokenize lowercases, strips punctuation, and removes English stopwords.
# The result is a Tokenized object with integer-encoded token IDs and a
# stable vocab dict that you hand straight to BM25.index().
tokens = bm25s.tokenize(doc_texts, stopwords="en")

print(f"  Vocab size:  {len(tokens.vocab)}")
print(f"  Sample IDs:  {tokens.ids[:1]}")  # list[list[int]] — one inner list per doc
print(f"  Sample vocab: {list(tokens.vocab.items())[:5]}")

print("Building BM25 index...")
retriever = bm25s.BM25()  # method='lucene' by default
retriever.index(tokens)
print("  Done.")


# --------------------------------------------------------------
# Step 3: Persist the index to disk
# --------------------------------------------------------------

INDEX_DIR.mkdir(parents=True, exist_ok=True)
retriever.save(str(INDEX_DIR))
# Save doc_ids in matching order so we can map indices back to IDs.
(INDEX_DIR / "doc_ids.txt").write_text("\n".join(str(d) for d in doc_ids))

print(f"\nIndex saved to {INDEX_DIR}")
print(f"  Files: {[f.name for f in INDEX_DIR.iterdir()]}")


# --------------------------------------------------------------
# Step 4: Run a demo query
# --------------------------------------------------------------


def search_bm25(query: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the top-k (doc_id, score) pairs for a query."""
    query_tokens = bm25s.tokenize([query], stopwords="en")
    indices, scores = retriever.retrieve(query_tokens, k=k)
    # indices[0] is a numpy array of integer positions in doc_ids.
    return [
        (doc_ids[i], float(scores[0][j]))
        for j, i in enumerate(indices[0].tolist())
    ]


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"\nDemo query: '{query}'\n")
    print(f"{'Rank':<6} {'Score':>8}  {'Doc ID':<10} {'Text (first 80 chars)'}")
    print("-" * 70)
    for i, (doc_id, score) in enumerate(search_bm25(query, k=5), 1):
        text = corpus.loc[corpus["_id"] == doc_id, "text"].iloc[0]
        print(f"  {i:<4} {score:>8.2f}  {doc_id:<10} {text[:80]}")

    print("\n-> Next step: Run 3_embed_corpus.py to build the dense index.")
