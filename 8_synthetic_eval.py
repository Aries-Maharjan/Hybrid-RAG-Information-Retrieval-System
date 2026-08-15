"""
Step 8: Build a synthetic BEIR-style eval set from your own corpus.

When you move from FiQA to your own data, you have no ground-truth qrels.
This script generates them:

    1. Sample 100 documents from your corpus
    2. For each doc, ask an LLM to generate a realistic user query
    3. Write BEIR-schema parquet files (corpus, queries, qrels)
    4. (Optional) Enrich qrels with LLM-as-judge on retrieval results

Uses Google Gemini (free API key from https://aistudio.google.com/apikey).
Cost: $0.00 (completely free).

Usage:
    python 8_synthetic_eval.py --corpus_path path/to/your/corpus.parquet
    python 8_synthetic_eval.py  # uses FiQA as a demo
"""

import os
import argparse
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
import google.generativeai as genai
from tqdm import tqdm

load_dotenv()

# Google Gemini -- free API key from https://aistudio.google.com/apikey
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("WARNING: GOOGLE_API_KEY not found in .env")
    print("  Get a FREE key at: https://aistudio.google.com/apikey")
    print("  Then add it to .env as: GOOGLE_API_KEY=your-key-here\n")

genai.configure(api_key=api_key or "dummy")

QUERY_GEN_MODEL = "gemini-3.5-flash-lite"
JUDGE_MODEL = "gemini-3.5-flash-lite"
SAMPLE_SIZE = 100
SEED = 42

OUTPUT_DIR = Path(__file__).parent / "data" / "synthetic_eval"


# --------------------------------------------------------------
# Step 1: Query generation prompt
# --------------------------------------------------------------

QUERY_GEN_PROMPT = """\
You are a user with a question. The following document contains the answer.
Generate a single realistic question that a user would ask, in their own words.

Rules:
- The question must be answerable by the document.
- Use natural language, not the document's exact phrasing.
- Avoid copying long phrases directly from the document.
- Keep it under 20 words.
- Return ONLY the question, nothing else.

Document:
{doc_text}

Question:"""


# --------------------------------------------------------------
# Step 2: Generate synthetic queries
# --------------------------------------------------------------


def generate_query(doc_text: str) -> str:
    """Generate a single synthetic query for a document."""
    # Truncate very long docs to avoid token limits
    truncated = doc_text[:3000] if len(doc_text) > 3000 else doc_text

    try:
        model = genai.GenerativeModel(QUERY_GEN_MODEL)
        response = model.generate_content(
            QUERY_GEN_PROMPT.format(doc_text=truncated),
            generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                max_output_tokens=50,
            ),
        )
        return response.text.strip().strip('"')
    except Exception as e:
        print("\n" + "=" * 60)
        print("API ERROR: Failed to generate query using Google Gemini API.")
        print("=" * 60)
        print(f"Error details: {e}")
        print("\nThis usually means your GOOGLE_API_KEY in .env is invalid or inactive.")
        print("Please make sure you have added a valid key from https://aistudio.google.com/apikey")
        print("=" * 60 + "\n")
        exit(1)


def build_synthetic_eval(
    corpus: pd.DataFrame,
    sample_size: int = SAMPLE_SIZE,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate a complete BEIR-style eval set from a corpus.

    Args:
        corpus: DataFrame with columns _id, title, text.
        sample_size: Number of documents to sample.
        seed: Random seed for reproducibility.

    Returns:
        (corpus_df, queries_df, qrels_df) all in BEIR schema.
    """
    # Sample documents
    sample = corpus.sample(n=min(sample_size, len(corpus)), random_state=seed)

    queries_data = []
    qrels_data = []

    print(f"Generating {len(sample)} synthetic queries with {QUERY_GEN_MODEL}...")
    for i, (_, row) in enumerate(tqdm(sample.iterrows(), total=len(sample))):
        doc_id = str(row["_id"])
        doc_text = row["text"]

        # Skip empty docs
        if not doc_text.strip():
            continue

        query_id = f"synth_{i}"

        try:
            query_text = generate_query(doc_text)
        except Exception as e:
            print(f"\n  Warning: Failed to generate query for doc {doc_id}: {e}")
            continue

        queries_data.append({"_id": query_id, "text": query_text})
        qrels_data.append({
            "query-id": query_id,
            "corpus-id": doc_id,
            "score": 1,
        })

        # Respect free-tier rate limits (15 RPM for Gemini)
        if (i + 1) % 14 == 0:
            time.sleep(62)  # pause every 14 requests to stay under 15 RPM

    queries_df = pd.DataFrame(queries_data)
    qrels_df = pd.DataFrame(qrels_data)

    return corpus, queries_df, qrels_df


# --------------------------------------------------------------
# Step 3: (Optional) LLM-as-judge enrichment
# --------------------------------------------------------------

JUDGE_PROMPT = """\
You are judging whether a document is relevant to a user's question.

Question: {query}

Document:
{doc_text}

Is this document relevant to answering the question? Reply with ONLY "yes" or "no"."""


def enrich_qrels_with_judge(
    queries_df: pd.DataFrame,
    qrels_df: pd.DataFrame,
    corpus_by_id: pd.DataFrame,
    retrieval_fn,
    top_n: int = 20,
) -> pd.DataFrame:
    """Enrich qrels by having an LLM judge retrieved candidates.

    For each synthetic query, run retrieval, take the top-N candidates,
    and ask an LLM to label each as relevant (1) or not (0). This catches
    the case where multiple docs answer the same question.

    Args:
        queries_df: DataFrame with _id, text columns.
        qrels_df: Existing qrels (will be augmented).
        corpus_by_id: DataFrame indexed by _id with 'text' column.
        retrieval_fn: Function(query_text, k) -> list[str] of doc_ids.
        top_n: Number of candidates to judge per query.

    Returns:
        Enriched qrels DataFrame.
    """
    new_qrels = []
    model = genai.GenerativeModel(JUDGE_MODEL)

    print(f"Enriching qrels with LLM-as-judge on top-{top_n} candidates...")
    for _, row in tqdm(queries_df.iterrows(), total=len(queries_df)):
        query_id = row["_id"]
        query_text = row["text"]

        # Get existing relevant docs for this query
        existing = set(
            qrels_df.loc[qrels_df["query-id"] == query_id, "corpus-id"].astype(str)
        )

        # Retrieve candidates
        candidate_ids = retrieval_fn(query_text, k=top_n)

        for doc_id in candidate_ids:
            if doc_id in existing:
                continue  # already labeled

            doc_text = corpus_by_id.loc[doc_id, "text"]
            if not doc_text.strip():
                continue

            # Truncate for judge
            truncated = doc_text[:2000]

            try:
                response = model.generate_content(
                    JUDGE_PROMPT.format(query=query_text, doc_text=truncated),
                    generation_config=genai.types.GenerationConfig(
                        temperature=0,
                        max_output_tokens=5,
                    ),
                )
                judgment = response.text.strip().lower()
                if judgment.startswith("yes"):
                    new_qrels.append({
                        "query-id": query_id,
                        "corpus-id": doc_id,
                        "score": 1,
                    })
            except Exception:
                continue  # skip on error

        # Rate limit
        time.sleep(4)

    if new_qrels:
        enriched = pd.concat([qrels_df, pd.DataFrame(new_qrels)], ignore_index=True)
        print(f"  Added {len(new_qrels)} new relevant judgments")
        return enriched

    print("  No new relevant docs found")
    return qrels_df


# --------------------------------------------------------------
# Step 4: Save to disk
# --------------------------------------------------------------


def save_eval_set(
    corpus_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    qrels_df: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    """Save the eval set as three BEIR-schema parquet files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    corpus_df.to_parquet(output_dir / "corpus.parquet", index=False)
    queries_df.to_parquet(output_dir / "queries.parquet", index=False)
    qrels_df.to_parquet(output_dir / "qrels.parquet", index=False)

    print(f"\nSaved eval set to {output_dir}/")
    print(f"  corpus.parquet:  {len(corpus_df)} docs")
    print(f"  queries.parquet: {len(queries_df)} queries")
    print(f"  qrels.parquet:   {len(qrels_df)} judgments")
    print(f"\nTo use: update DATA_DIR in utils/retrievers.py to point here,")
    print(f"then re-run 2_build_bm25.py, 3_embed_corpus.py, and 6_evaluate.py.")


# --------------------------------------------------------------
# Main
# --------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a synthetic BEIR-style eval set from a corpus"
    )
    parser.add_argument(
        "--corpus_path", type=str, default=None,
        help="Path to corpus parquet file. Defaults to FiQA corpus.",
    )
    parser.add_argument(
        "--sample_size", type=int, default=SAMPLE_SIZE,
        help=f"Number of docs to sample (default: {SAMPLE_SIZE})",
    )
    parser.add_argument(
        "--output_dir", type=str, default=str(OUTPUT_DIR),
        help=f"Output directory (default: {OUTPUT_DIR})",
    )
    args = parser.parse_args()

    if not api_key or api_key == "your-google-api-key-here":
        print("\n" + "=" * 60)
        print("ERROR: Missing or Invalid API Key!")
        print("=" * 60)
        print("Please configure a valid Google Gemini API key in your .env file.")
        print("1. Get a FREE key from: https://aistudio.google.com/apikey")
        print("2. Open your .env file and set: GOOGLE_API_KEY=your-actual-key")
        print("=" * 60 + "\n")
        exit(1)

    # Load corpus
    if args.corpus_path:
        corpus = pd.read_parquet(args.corpus_path)
    else:
        print("No corpus_path provided, using FiQA as demo...")
        corpus = pd.read_parquet(
            Path(__file__).parent / "data" / "fiqa" / "corpus.parquet"
        )

    print(f"Corpus: {len(corpus)} documents")
    print(f"Sample size: {args.sample_size}")
    print(f"Model: {QUERY_GEN_MODEL} (FREE)")
    print()

    # Generate eval set
    corpus_df, queries_df, qrels_df = build_synthetic_eval(
        corpus, sample_size=args.sample_size
    )

    # Save
    save_eval_set(corpus_df, queries_df, qrels_df, Path(args.output_dir))

    # Show samples
    print(f"\nSample generated queries:")
    for _, row in queries_df.head(5).iterrows():
        qrel = qrels_df[qrels_df["query-id"] == row["_id"]].iloc[0]
        print(f"  Q: {row['text']}")
        print(f"     Source doc: {qrel['corpus-id']}")
        print()
