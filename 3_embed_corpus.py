"""
Step 3: Embed the corpus with BAAI/bge-large-en-v1.5 (free, local).

Dense embeddings catch paraphrase. A query that says 'park my emergency fund'
matches a document that says 'safe place for short-term savings', even though
no word overlaps. They lose on exact symbols and rare terms (the BM25 win
condition: ticker symbols, tax form codes, regulation names).

Key details:
    - Model: BAAI/bge-large-en-v1.5 (63.55 MTEB, free, local)
    - Output: (N, 1024) numpy matrix, cached as .npy
    - Pre-normalize once: cosine similarity = dot product at query time
    - No API key required. Model downloads once (~1.3 GB).

Usage:
    python 3_embed_corpus.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# Limit PyTorch CPU thread count to 1 to avoid thread contention context switching slowdowns on CPU.
torch.set_num_threads(1)

MODEL_NAME = "all-MiniLM-L6-v2"

DATA_DIR = Path(__file__).parent / "data" / "fiqa"
INDEX_DIR = Path(__file__).parent / "indexes" / "dense"
INDEX_DIR.mkdir(parents=True, exist_ok=True)


from utils.retrievers import load_corpus, LIMIT_CORPUS

# --------------------------------------------------------------
# Step 1: Load the embedding model
# --------------------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading embedding model: {MODEL_NAME} on {device.upper()}")
print("  (First run downloads ~100 MB, cached after.)")
model = SentenceTransformer(MODEL_NAME, device=device)
print("  Model loaded.\n")


# --------------------------------------------------------------
# Step 2: Load corpus and handle empty docs
# --------------------------------------------------------------

corpus = load_corpus()
doc_ids = corpus["_id"].tolist()

# Empty docs break embedding. ~38 FiQA docs have blank text; we swap in
# a placeholder so the row order stays aligned with the BM25 index.
doc_texts = [t.strip() or "[empty document]" for t in corpus["text"].tolist()]

empty_count = sum(1 for t in corpus["text"].tolist() if not t.strip())
print(f"Corpus: {len(doc_texts)} documents ({empty_count} empty -> placeholder)")


# --------------------------------------------------------------
# Step 3: Build or load the cached embedding matrix
# --------------------------------------------------------------

embeddings_path = INDEX_DIR / "embeddings.npy"

if embeddings_path.exists() and np.load(embeddings_path).shape[0] == len(doc_texts):
    print(f"Loading cached embeddings from {embeddings_path}")
    doc_embeddings = np.load(embeddings_path)
    print(f"  Shape: {doc_embeddings.shape}")
else:
    import os
    import torch
    torch.set_num_threads(os.cpu_count() or 8)

    print(f"Embedding {len(doc_texts)} docs with {MODEL_NAME}")
    print(f"  Batch size: 512")

    # sentence-transformers handles batching internally with show_progress_bar.
    doc_embeddings = model.encode(
        doc_texts,
        batch_size=512,
        show_progress_bar=True,
        normalize_embeddings=True,  # Pre-normalize for dot-product search
    )
    doc_embeddings = doc_embeddings.astype(np.float32)

    np.save(embeddings_path, doc_embeddings)
    print(f"  Saved to {embeddings_path}")
    print(f"  Shape: {doc_embeddings.shape}")


# --------------------------------------------------------------
# Step 4: Pre-normalize for fast cosine similarity
# --------------------------------------------------------------

# The encode() call above already normalizes if normalize_embeddings=True,
# but if loading from cache we normalize again to be safe.
norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
norms = np.where(norms == 0, 1, norms)
doc_embeddings_normed = doc_embeddings / norms

print(f"\nEmbeddings ready. Matrix shape: {doc_embeddings_normed.shape}")


# --------------------------------------------------------------
# Step 5: Demo dense search
# --------------------------------------------------------------


def search_dense(query: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the top-k (doc_id, similarity) pairs for a query."""
    query_vec = model.encode([query], normalize_embeddings=True)[0]
    scores = doc_embeddings_normed @ query_vec.astype(np.float32)
    top_k = np.argsort(-scores)[:k]
    return [(doc_ids[i], float(scores[i])) for i in top_k]


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"\nDemo query: '{query}'\n")
    print(f"{'Rank':<6} {'Score':>8}  {'Doc ID':<10} {'Text (first 80 chars)'}")
    print("-" * 70)
    for i, (doc_id, score) in enumerate(search_dense(query, k=5), 1):
        text = corpus.loc[corpus["_id"] == doc_id, "text"].iloc[0]
        print(f"  {i:<4} {score:>8.4f}  {doc_id:<10} {text[:80]}")

    print("\n-> Next step: Run 4_hybrid_rrf.py to fuse BM25 + dense with RRF.")
