"""
BM25 and dense retrievers wrapped in classes with a .search(query, k) API.

Both return list[tuple[str, float]] -- a ranked list of (doc_id, score) pairs.
The numbered experiment scripts (2 through 6) import from here so each can
focus on the new concept it introduces instead of re-loading state.

Uses BAAI/bge-large-en-v1.5 for embeddings (free, local, no API key needed).
"""

from pathlib import Path

# pyrefly: ignore [missing-import]
import bm25s
import numpy as np
import pandas as pd
import os
import torch
# Use available CPU logical cores for fast multi-threaded embedding.
torch.set_num_threads(os.cpu_count() or 8)

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data" / "fiqa"
BM25_DIR = ROOT / "indexes" / "bm25"
DENSE_DIR = ROOT / "indexes" / "dense"

# Free, local embedding model -- no API key required.
# all-MiniLM-L6-v2: 56.0 MTEB, 384-dim, ~90MB download (one-time).
# Extremely fast on CPU (~4 minutes for 5000 docs).
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Lazy-loaded singleton so we only load the model once across all imports.
_embedding_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    """Return the shared embedding model, loading it on first call."""
    global _embedding_model
    if _embedding_model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} on {device.upper()} ...")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
        print("  Done.")
    return _embedding_model


# Centralized configuration to limit the corpus size for CPU testing.
# Set LIMIT_CORPUS = None to index and query the entire 57,638 document corpus.
# Set to a smaller value (e.g. 5000) for fast indexing and execution on CPU.
LIMIT_CORPUS = None


def load_corpus() -> pd.DataFrame:
    """Load the FiQA corpus parquet. Returns a DataFrame with _id, title, text."""
    df = pd.read_parquet(DATA_DIR / "corpus.parquet")
    if LIMIT_CORPUS is not None:
        df = df.iloc[:LIMIT_CORPUS]
    return df


# --------------------------------------------------------------
# BM25 Sparse Retriever
# --------------------------------------------------------------


class BM25Retriever:
    """Keyword-based retrieval using bm25s.

    Loads a pre-built BM25 index from disk. Build the index first
    by running 2_build_bm25.py.
    """

    def __init__(self) -> None:
        if not BM25_DIR.exists():
            raise FileNotFoundError(
                f"BM25 index not found at {BM25_DIR}. "
                "Run 2_build_bm25.py first to build and persist the index."
            )
        self._retriever = bm25s.BM25.load(str(BM25_DIR))
        self._doc_ids = (BM25_DIR / "doc_ids.txt").read_text().splitlines()

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return the top-k (doc_id, score) pairs for a query."""
        tokens = bm25s.tokenize([query], stopwords="en")
        indices, scores = self._retriever.retrieve(tokens, k=k)
        return [
            (self._doc_ids[i], float(scores[0][j]))
            for j, i in enumerate(indices[0].tolist())
        ]


# --------------------------------------------------------------
# Dense Retriever (BAAI/bge-small-en-v1.5 -- free, local)
# --------------------------------------------------------------


class DenseRetriever:
    """Semantic retrieval using pre-computed dense embeddings.

    Uses BAAI/bge-small-en-v1.5 (local, free). Loads a pre-built
    embedding matrix (.npy) from disk. Build it first by running
    3_embed_corpus.py.
    """

    def __init__(self) -> None:
        embeddings_path = DENSE_DIR / "embeddings.npy"
        if not embeddings_path.exists():
            raise FileNotFoundError(
                f"Embeddings not found at {embeddings_path}. "
                "Run 3_embed_corpus.py first to embed the corpus."
            )
        corpus = load_corpus()
        self._doc_ids = corpus["_id"].tolist()
        raw = np.load(embeddings_path)
        # Pre-normalize once: cosine similarity becomes a dot product.
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        self._embeddings = raw / norms
        self._model = get_embedding_model()

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string and return a unit-norm vector.

        BGE models recommend prefixing queries with 'Represent this sentence:
        ' for retrieval, but sentence-transformers handles this via the
        model's built-in prompt configuration.
        """
        vec = self._model.encode([query], normalize_embeddings=True)[0]
        return vec.astype(np.float32)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return the top-k (doc_id, similarity) pairs for a query."""
        query_vec = self._embed_query(query)
        scores = self._embeddings @ query_vec
        top_k = np.argsort(-scores)[:k]
        return [(self._doc_ids[i], float(scores[i])) for i in top_k]
