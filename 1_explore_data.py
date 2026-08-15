"""
Step 1: Explore the FiQA-2018 benchmark dataset.

Load the three parquet files (corpus, queries, qrels), inspect their shape,
look at sample documents and queries, and understand what 'relevance' means
in the BEIR retrieval schema.

FiQA is financial question answering. A query is a finance question
('Where should I park my rainy-day fund?'), a document is a forum post or
opinion article, and a qrel says 'this document answers that question'.

Run data/download_fiqa.py first if you haven't yet.

Usage:
    python 1_explore_data.py
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data" / "fiqa"


# --------------------------------------------------------------
# Step 1: Load and inspect the three parquet files
# --------------------------------------------------------------

print("=" * 60)
print("LOADING FiQA-2018 BENCHMARK")
print("=" * 60)

corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")
queries = pd.read_parquet(DATA_DIR / "queries.parquet")
qrels = pd.read_parquet(DATA_DIR / "qrels.parquet")

print(f"\nCorpus:  {len(corpus):>6} documents")
print(f"Queries: {len(queries):>6} queries")
print(f"Qrels:   {len(qrels):>6} relevance judgments")

print(f"\nCorpus columns: {list(corpus.columns)}")
print(f"Queries columns: {list(queries.columns)}")
print(f"Qrels columns:  {list(qrels.columns)}")


# --------------------------------------------------------------
# Step 2: Look at sample documents
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("SAMPLE DOCUMENT")
print("=" * 60)

sample_doc = corpus.iloc[0]
print(f"  _id:   {sample_doc['_id']}")
print(f"  title: {sample_doc['title']}")
print(f"  text:  {sample_doc['text'][:200]}...")


# --------------------------------------------------------------
# Step 3: Look at document length distribution
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("DOCUMENT LENGTH DISTRIBUTION (word count)")
print("=" * 60)

corpus["word_count"] = corpus["text"].str.split().str.len()
print(corpus["word_count"].describe().to_string())

# Key insight: FiQA forum posts are short. Median ~100 words,
# all well under the 8,191-token embedding input cap.
# Chunking is a no-op for this dataset.
short_docs = (corpus["word_count"] < 200).sum()
print(f"\nDocs under 200 words: {short_docs} ({short_docs/len(corpus)*100:.1f}%)")
print("-> FiQA docs are short. No chunking needed for this corpus.")


# --------------------------------------------------------------
# Step 4: Filter to test queries (those with ground truth)
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("TEST QUERIES")
print("=" * 60)

test_query_ids = set(qrels["query-id"].astype(str))
test_queries = queries[queries["_id"].astype(str).isin(test_query_ids)]
print(f"Queries with ground truth (test set): {len(test_queries)}")
print(f"Total queries in dataset:             {len(queries)}")


# --------------------------------------------------------------
# Step 5: Inspect one query and its relevant docs
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("EXAMPLE: ONE QUERY AND ITS RELEVANT DOCUMENTS")
print("=" * 60)

query = test_queries.iloc[0]
print(f"\n  Query _id:  {query['_id']}")
print(f"  Query text: {query['text']}")

relevant = qrels[qrels["query-id"].astype(str) == str(query["_id"])]
relevant_ids = list(relevant["corpus-id"].astype(str))
print(f"\n  Relevant docs ({len(relevant_ids)}): {relevant_ids}")

for doc_id in relevant_ids[:3]:  # show up to 3
    doc_text = corpus.loc[corpus["_id"].astype(str) == doc_id, "text"]
    if not doc_text.empty:
        print(f"\n  [{doc_id}] {doc_text.iloc[0][:150]}...")


# --------------------------------------------------------------
# Step 6: Relevance stats
# --------------------------------------------------------------

print("\n" + "=" * 60)
print("RELEVANCE STATISTICS")
print("=" * 60)

rels_per_query = qrels.groupby("query-id").size()
print(f"Relevant docs per query:")
print(f"  Mean:   {rels_per_query.mean():.1f}")
print(f"  Median: {rels_per_query.median():.1f}")
print(f"  Max:    {rels_per_query.max()}")
print(f"  Min:    {rels_per_query.min()}")

print("\n-> Next step: Run 2_build_bm25.py to build the sparse index.")
