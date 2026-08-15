"""
Step 7: Generate answers with an LLM using retrieved context.

This is the 'G' in RAG. We take the top-5 reranked passages, stuff them
as context into an LLM prompt, and get a grounded answer.

Uses Google Gemini (free API key from https://aistudio.google.com/apikey).
No payment required.

Key design:
    - System prompt defines citation rules and refusal behavior
    - Retrieved passages include doc IDs for traceability
    - Model is instructed to cite [doc_id] and refuse when context is insufficient
    - Top-5 reranked passages (can go to top-10 with larger context models)

Usage:
    python 7_generate.py
    python 7_generate.py --query "What is dollar-cost averaging?"
"""

import os
import argparse
from textwrap import dedent

from dotenv import load_dotenv
import google.generativeai as genai

from utils.retrievers import BM25Retriever, DenseRetriever, load_corpus
from utils.reranker import search_reranked

load_dotenv()

# Google Gemini -- free API key from https://aistudio.google.com/apikey
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("WARNING: GOOGLE_API_KEY not found in .env")
    print("  Get a FREE key at: https://aistudio.google.com/apikey")
    print("  Then add it to .env as: GOOGLE_API_KEY=your-key-here")
    print("  Steps 1-6 (retrieval + evaluation) work without it.\n")

genai.configure(api_key=api_key or "dummy")
LLM_MODEL = "gemini-3.5-flash-lite"  # newer gen with separate free-tier quota

TOP_K = 5  # Number of reranked passages to stuff as context


# --------------------------------------------------------------
# Step 1: Load retrievers and corpus
# --------------------------------------------------------------

print("Loading pipeline components...")
bm25 = BM25Retriever()
dense = DenseRetriever()
corpus_by_id = load_corpus().set_index("_id")
print("  Done.\n")


# --------------------------------------------------------------
# Step 2: System prompt with citation rules
# --------------------------------------------------------------

SYSTEM_PROMPT = dedent("""\
    You are a helpful financial assistant that answers questions using ONLY
    the provided context passages. Follow these rules strictly:

    1. Answer the user's question based solely on the provided context.
    2. Cite your sources using [doc_id] notation after each claim.
    3. If the context does not contain enough information to answer the
       question, say: "I don't have enough information in the provided
       documents to answer this question."
    4. Do NOT make up information or use knowledge outside the provided context.
    5. Be concise but thorough. Aim for 2-4 sentences unless a longer
       answer is clearly needed.
    6. If multiple passages support a claim, cite all relevant doc IDs.
""")


# --------------------------------------------------------------
# Step 3: Build the context block from retrieved passages
# --------------------------------------------------------------


def format_context(results: list[tuple[str, float]]) -> str:
    """Format retrieved passages into a numbered context block."""
    passages = []
    for i, (doc_id, score) in enumerate(results, 1):
        text = corpus_by_id.loc[doc_id, "text"]
        passages.append(
            f"[Passage {i}] (doc_id: {doc_id}, relevance: {score:.4f})\n{text}"
        )
    return "\n\n---\n\n".join(passages)


# --------------------------------------------------------------
# Step 4: Generate an answer
# --------------------------------------------------------------


def generate_answer(query: str, top_k: int = TOP_K) -> dict:
    """Run the full RAG pipeline: retrieve -> rerank -> generate.

    Returns a dict with 'query', 'answer', 'sources', and 'context'.
    """
    # Retrieve + rerank
    results = search_reranked(query, bm25, dense, corpus_by_id, k=top_k)

    # Build context
    context = format_context(results)

    # Build the prompt
    prompt = dedent(f"""\
        {SYSTEM_PROMPT}

        Context passages:
        {context}

        ---

        Question: {query}
    """)

    # Call Gemini
    try:
        model = genai.GenerativeModel(LLM_MODEL)
        response = model.generate_content(prompt)
        answer = response.text
    except Exception as e:
        print("\n" + "=" * 60)
        print("API ERROR: Failed to generate response from Google Gemini API.")
        print("=" * 60)
        print(f"Error details: {e}")
        print("\nThis usually means your GOOGLE_API_KEY in .env is invalid or inactive.")
        print("Please make sure you have added a valid key from https://aistudio.google.com/apikey")
        print("=" * 60 + "\n")
        exit(1)

    return {
        "query": query,
        "answer": answer,
        "sources": [(doc_id, score) for doc_id, score in results],
        "model": LLM_MODEL,
    }


# --------------------------------------------------------------
# Step 5: Interactive demo
# --------------------------------------------------------------


def run_demo(query: str) -> None:
    """Run a single query through the full RAG pipeline and display results."""
    print(f"Query: '{query}'\n")
    print("Retrieving and reranking...")

    result = generate_answer(query)

    print(f"\n{'=' * 60}")
    print("ANSWER")
    print(f"{'=' * 60}")
    print(f"\n{result['answer']}\n")

    print(f"{'=' * 60}")
    print("SOURCES (top-{} reranked passages)".format(TOP_K))
    print(f"{'=' * 60}")
    for i, (doc_id, score) in enumerate(result["sources"], 1):
        text = corpus_by_id.loc[doc_id, "text"][:100]
        print(f"\n  {i}. [{doc_id}] (relevance: {score:.4f})")
        print(f"     {text}...")

    print(f"\n  LLM: {result['model']} (FREE)")


EXAMPLE_QUERIES = [
    "Where should I park my rainy-day fund?",
    "What is the difference between a Roth IRA and a traditional IRA?",
    "How does dollar-cost averaging work?",
    "Should I pay off my mortgage early or invest the money?",
    "What are the tax implications of selling stock at a loss?",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG answer generation")
    parser.add_argument(
        "--query", type=str, default=None,
        help="Query to answer. If not provided, runs example queries."
    )
    parser.add_argument(
        "--interactive", action="store_true",
        help="Enter interactive mode for continuous queries."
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

    if args.interactive:
        print("Interactive RAG mode. Type 'quit' to exit.\n")
        while True:
            query = input("\nYour question: ").strip()
            if query.lower() in ("quit", "exit", "q"):
                break
            if query:
                run_demo(query)
    elif args.query:
        run_demo(args.query)
    else:
        # Run one example query
        run_demo(EXAMPLE_QUERIES[0])
        print(f"\n{'=' * 60}")
        print("TIP: Run with --interactive for continuous Q&A mode")
        print(f"     Or --query \"your question here\"")
