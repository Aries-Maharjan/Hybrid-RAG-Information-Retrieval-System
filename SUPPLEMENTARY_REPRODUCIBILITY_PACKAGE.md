# Supplementary Reproducibility Package

**Paper Title:** *A Comparative Evaluation of Hybrid Retrieval and Cross-Encoder Reranking for Financial Question Answering*  
**Authors:** Aries Maharjan, Kshitiz Adhikari  
**Affiliation:** Department of Electronics and Computer Engineering, National College of Engineering, Lalitpur, Nepal  
**Repository:** `Hybrid-RAG-Information-Retrieval-System-master`  

---

## 1. Overview and Reproducibility Directives

This supplementary reproducibility package provides the complete technical specifications, sampling algorithms, preprocessing logic, random seeds, and execution procedures necessary to replicate all empirical results, retrieval tables (Tables II, III, IV, V, VI), efficiency metrics, and downstream generation evaluations presented in the paper.

---

## 2. Hardware and Environment Specification

### 2.1 Compute Environment
* **Operating System:** Windows 10 / 11 / Linux (Ubuntu 20.04+)
* **Python Runtime:** Python 3.10+ / 3.11
* **Hardware Profile:** Standard Consumer CPU / Single GPU (CUDA optional; all experiments optimized for fast multi-threaded CPU execution).
* **System RAM Footprint:**
  * BM25 Inverted Index: ~31.50 MB
  * Dense Embeddings Matrix (57,638 documents × 384 float32 dimensions): ~84.43 MB
  * Neural Model Weights (`all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-6-v2`): ~180.00 MB
  * **Total Local RAM Required:** ~295.93 MB

### 2.2 Model Checkpoints
* **Dense Bi-Encoder:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors, cosine similarity via dot product on $L_2$-normalized vectors).
* **Cross-Encoder Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (sequence pair classifier trained on MS MARCO passage ranking).
* **Generative Model & LLM-as-a-Judge:** Google Gemini `gemini-3.5-flash-lite` via the Google Generative AI SDK.

---

## 3. Dataset Provenance & Exact FiQA Sampling Procedure

### 3.1 Dataset Structure (BEIR FiQA-2018)
The benchmark is evaluated on the standard BEIR release of the FiQA-2018 dataset (WWW'18 Opinion-based Question Answering Challenge):
* **Corpus (`corpus.parquet`):** 57,638 financial forum posts and opinion articles.
* **Full Query Release (`queries.parquet`):** 6,648 natural-language financial questions.
* **Ground Truth Qrels (`qrels.parquet`):** Contains relevance judgments. The labeled evaluation partition consists of exactly **648 test queries** with verified ground truth (average of ~2.6 relevant documents per query; binary relevance $\text{rel} \in \{0, 1\}$).

### 3.2 Labeled Split Filtering Requirement
To avoid evaluation leakage and prevent artificial zero-NDCG penalties, queries must be filtered against the test qrels before sampling:
$$\mathcal{Q}_{\text{test\_labeled}} = \{ q \in \mathcal{Q} \mid q.\_id \in \text{keys}(\mathcal{Q}_{\text{rels}}) \}$$
$$|\mathcal{Q}_{\text{test\_labeled}}| = 648$$

### 3.3 Sampling Algorithm and Random Seed
To balance computational feasibility on standard hardware (where reranking $N$ queries against 50 candidates requires $N \times 50$ forward passes), a fixed random sample of **$N = 50$ queries** is drawn using **Seed 42**:

```python
import pandas as pd
from collections import defaultdict

# 1. Load Parquet Data
queries = pd.read_parquet("data/fiqa/queries.parquet")
qrels_df = pd.read_parquet("data/fiqa/qrels.parquet")

# 2. Build Ground-Truth Qrels Mapping
qrels = defaultdict(dict)
for _, row in qrels_df.iterrows():
    qrels[str(row["query-id"])][str(row["corpus-id"])] = int(row["score"])

# 3. Filter Down to 648 Labeled Test Queries
queries_with_qrels = queries[queries["_id"].astype(str).isin(qrels.keys())].copy()

# 4. Fixed Random Sampling (Seed 42, N = 50)
SEED = 42
RERANK_SAMPLE_SIZE = 50
sample = queries_with_qrels.sample(n=RERANK_SAMPLE_SIZE, random_state=SEED)
```

---

## 4. Complete Manifest of the 50 Sampled Query Identifiers

When executing the deterministic sampling above (`random_state=42`, `n=50` from the 648 labeled test queries), the resulting evaluation set comprises the following 50 queries (persisted in [`data/fiqa_sampled_50_queries.json`](data/fiqa_sampled_50_queries.json) and [`data/fiqa_sampled_50_queries.csv`](data/fiqa_sampled_50_queries.csv)):

| # | Query ID (`_id`) | Query Text | Relevant Corpus Doc IDs |
| :---: | :---: | :--- | :--- |
| **1** | `3394` | What is the easiest way to back-test index funds and ETFs? | `445971`, `342258`, `129319`, `570664` |
| **2** | `5505` | Can I deduct interest and fees on a loan for qualified medical expenses? | `100387` |
| **3** | `6792` | Where to find the full book of outstanding bids/asks for a stock? | `485973` |
| **4** | `6909` | Why do stocks priced above $2.00 on the ASX sometimes move in $0.005 increments? | `127012` |
| **5** | `4946` | Something looks off about Mitsubishi financial data | `121690` |
| **6** | `4125` | Alternative means of salary for my employees | `344648`, `72046` |
| **7** | `6009` | Why can low volume move a stock price drastically? | `228983` |
| **8** | `9598` | How do index funds actually work? | `379311` |
| **9** | `10645` | Explain the details and benefits of rebalancing a retirement portfolio? | `588607`, `22221` |
| **10** | `7441` | Since many brokers disallow investors from shorting sub-$5 stocks, why don't all companies split their stock until it is sub-$5 | `537418`, `514500`, `117576` |
| **11** | `5080` | Is there a standard or best practice way to handle money from an expiring UTMA account? | `256055` |
| **12** | `9329` | Interactive Brokers: IOPTS and list of structured products | `523913`, `326991` |
| **13** | `6479` | Trading on exchanges or via brokerage companies? | `272008`, `404339` |
| **14** | `8513` | Buy on dip when earnings fail? | `270573` |
| **15** | `10109` | Why does Charles Schwab have a Mandatory Settlement Period after selling stocks? | `28314`, `506374`, `93231`, `156029`, `406974`, `499849`, `566591` |
| **16** | `4844` | How to read bond yield quotes? What do the time, coupon, price, yield, and time mean? | `275257`, `192193` |
| **17** | `8544` | Strategies to recover from a bad short-term call options purchase where the underlying dropped instead? | `214003`, `267113` |
| **18** | `4823` | Close to retirement & we may move within 7 years. Should we re-finance our mortgage, or not? | `104726`, `362919`, `561929` |
| **19** | `1085` | How do disputed debts work on credit reports? | `467737`, `393710` |
| **20** | `2388` | Do financial advisors get better deals on mortgages? | `104988` |
| **21** | `6891` | What is the theory behind Rick Van Ness's risk calculation in the video about diversification? | `277217`, `463837`, `474351` |
| **22** | `2568` | How to pay with cash when car shopping? | `139047`, `388798`, `296769`, `346042`, `108739`, `590082`, `127353` |
| **23** | `7702` | Bond ETFs vs actual bonds | `387277`, `558924` |
| **24** | `2376` | Why do gas stations charge different amounts in the same local area? | `64263`, `549833`, `91545`, `324411`, `114417`, `407455`, `402249`, `244961` |
| **25** | `4339` | What could happen to Detroit Municipal bonds because of Detroit's filing for bankruptcy? | `386531`, `488615` |
| **26** | `5427` | How do auto-loan payments factor into taxes for cars that are solely used by dependent(s)? | `200603`, `323284` |
| **27** | `7734` | Can PE ratio of stocks be compared to other investments? | `226070`, `433905` |
| **28** | `2486` | Is working on a W2 basis, with benefits paid to me, a good idea? | `487791` |
| **29** | `7071` | ESPP strategy - Sell right away or hold? | `124230`, `238629` |
| **30** | `8537` | What is an “Options Account”? | `6574` |
| **31** | `7178` | Should an ADR that is being delisted be sold off? | `401329` |
| **32** | `4777` | How to finance necessary repairs to our home in order to sell it? | `590710` |
| **33** | `2398` | Frustrated Landlord | `118730`, `509391`, `363810`, `224654`, `590489` |
| **34** | `849` | Accounting for reimbursements that exceed actual expenses | `557186` |
| **35** | `7534` | Can you explain why it's better to invest now rather than waiting for the market to dip? | `175821`, `89714`, `358125` |
| **36** | `5021` | Is there a more flexible stock chart service, e.g. permitting choice of colours when comparing multiple stocks? | `589285` |
| **37** | `6131` | Is it ever a good idea to close credit cards? | `326094`, `365263`, `218088`, `252534`, `381720`, `235452`, `170204`, `416679`, `334111`, `2460`, `368806`, `258465` |
| **38** | `10136` | How to minimise the risk of a reduction in purchase power in case of Brexit for money held in a bank account? | `526115`, `152316`, `290930` |
| **39** | `9548` | How do I research, analyze, and choose the right mutual fund for a roth ira? | `297290` |
| **40** | `4942` | find stock composition of a publicly traded fund | `357685` |
| **41** | `5090` | Should I take a student loan to pursue my undergraduate studies in France? | `436493`, `12988` |
| **42** | `6005` | Why might it be advisable to keep student debt vs. paying it off quickly? | `135415`, `478457`, `345895`, `73310`, `384626`, `176498`, `149500`, `572272`, `414288`, `507544`, `390689`, `414534`, `270856` |
| **43** | `7533` | Investing tax (savings) | `162668`, `93853` |
| **44** | `8034` | What is the average cost of a portfolio on a trading site? | `597351` |
| **45** | `2330` | How can I determine if a debt consolidation offer is real or a scam? | `478514`, `104221` |
| **46** | `7803` | Can the Delta be used to calculate the option premium given a certain target? | `565926`, `157504` |
| **47** | `1933` | UK sole trader who often buys products/services on behalf of clients – do I deduct from declared income or claim as allowable expenses? | `183612` |
| **48** | `6849` | What do the points in a stock market index epresent? | `44601` |
| **49** | `7448` | If an index goes up because an underlying company issues more shares, what happens to the ETF | `418150` |
| **50** | `42` | What are the ins/outs of writing equipment purchases off as business expenses in a home based business? | `272709`, `327263`, `331981` |

---

## 5. Exact Preprocessing Implementation

### 5.1 Identifier Normalization & Type Safety
To prevent silent type-mismatch join failures during BEIR evaluation, all identifiers across corpus, queries, and qrels are cast to strings immediately upon loading:
```python
doc_id = str(row["_id"])
query_id = str(row["query-id"])
corpus_id = str(row["corpus-id"])
```

### 5.2 Empty Document Handling
The FiQA-2018 corpus contains exactly 38 documents with empty or whitespace-only text fields. To maintain a strict 1-to-1 index row alignment across sparse and dense indices without NaN embeddings:
```python
# Blank documents are mapped to a placeholder before embedding
doc_texts = [t.strip() or "[empty document]" for t in corpus["text"].tolist()]
```

### 5.3 BM25 Sparse Preprocessing
BM25 uses the high-performance `bm25s` engine with Lucene scoring parameters ($k_1 = 1.5, b = 0.75$). Text is lowercased, stripped of punctuation, and English stopwords are removed:
```python
import bm25s

# Indexing & Query Tokenization
tokens = bm25s.tokenize(doc_texts, stopwords="en")
retriever = bm25s.BM25()
retriever.index(tokens)

# Search Tokenization
query_tokens = bm25s.tokenize([query_text], stopwords="en")
indices, scores = retriever.retrieve(query_tokens, k=50)
```

### 5.4 Dense Embeddings Preprocessing & Cosine Normalization
The bi-encoder (`all-MiniLM-L6-v2`) consumes raw passage text without stopword removal to preserve syntactic context. Vectors are pre-normalized with $L_2$-norm once so that cosine similarity reduces to matrix-vector dot products:
```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = model.encode(doc_texts, batch_size=512, normalize_embeddings=True)

# Cosine similarity search via dot product
query_vec = model.encode([query_text], normalize_embeddings=True)[0]
scores = doc_embeddings @ query_vec.astype(np.float32)
top_k = np.argsort(-scores)[:50]
```

### 5.5 Reciprocal Rank Fusion (RRF)
RRF merges ranked candidate lists from BM25 ($R_{\text{BM25}}$) and Dense ($R_{\text{Dense}}$) using smoothing constant $k = 60$:
$$\text{RRF\_Score}(d) = \sum_{m \in \{\text{BM25}, \text{Dense}\}} \frac{1}{k + r_m(d)}$$

```python
def hybrid_candidates(query, bm25, dense, candidate_k=50, k_rrf=60):
    bm25_res = bm25.search(query, k=candidate_k)
    dense_res = dense.search(query, k=candidate_k)
    
    rrf_scores = defaultdict(float)
    for rank, (doc_id, _) in enumerate(bm25_res, start=1):
        rrf_scores[doc_id] += 1.0 / (k_rrf + rank)
    for rank, (doc_id, _) in enumerate(dense_res, start=1):
        rrf_scores[doc_id] += 1.0 / (k_rrf + rank)
        
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:candidate_k]
```

### 5.6 Cross-Encoder Reranking
The top-50 candidates from RRF are paired with the query and rescored by `cross-encoder/ms-marco-MiniLM-L-6-v2`:
```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
pairs = [[query, corpus_by_id.loc[doc_id, "text"][:1000]] for doc_id in candidate_ids]
scores = reranker.predict(pairs)
reranked_order = sorted(zip(candidate_ids, scores), key=lambda x: x[1], reverse=True)[:10]
```

---

## 6. Evaluation Metric Definitions & Conventions

### 6.1 Multiplied Ranking Scores Convention
All ranking metrics (NDCG@10 and MRR@10) are reported on a **$0\text{--}100$ multiplied score scale** ($\text{Metric} \times 100$), whereas coverage metrics (Recall and Precision) are reported as percentages ($\%$):

* **NDCG@10:**
  $$\text{NDCG@10} = \frac{\text{DCG@10}}{\text{IDCG@10}} \times 100, \quad \text{where} \quad \text{DCG@10} = \sum_{i=1}^{10} \frac{\text{rel}_i}{\log_2(i + 1)}$$
* **MRR@10:**
  $$\text{MRR@10} = \left( \frac{1}{\text{rank}_{\text{first\_relevant}}} \right) \times 100$$
* **Recall@$k$:**
  $$\text{Recall@}k = \frac{|\text{Retrieved}_k \cap \text{Relevant}|}{|\text{Relevant}|} \times 100\%$$
* **Precision@$k$:**
  $$\text{Precision@}k = \frac{|\text{Retrieved}_k \cap \text{Relevant}|}{k} \times 100\%$$

### 6.2 Generation Quality Metrics (LLM-as-a-Judge)
Evaluated across $N = 10$ test queries using `gemini-3.5-flash-lite`:
* **Context Faithfulness (Groundedness) = 97.50%**: Fraction of claims in the generated response directly supported by retrieved context passages.
* **Answer Relevance = 66.80%**: Directness and completeness in answering the user financial question.

---

## 7. Step-by-Step Reproduction Commands

To replicate all experimental findings from scratch:

```bash
# 1. Clone repository and install dependencies
git clone https://github.com/Aries-Maharjan/Image-classifier-with-TenserFlow.git
cd Hybrid-RAG-Information-Retrieval-System-master
pip install -r requirements.txt

# 2. Download and prepare the FiQA-2018 dataset
python data/download_fiqa.py

# 3. Build the BM25 inverted index
python 2_build_bm25.py

# 4. Compute and cache the dense embeddings matrix
python 3_embed_corpus.py

# 5. Run the full retrieval benchmark (generates data/eval_results_retrieval.json)
python 6_evaluate.py

# 6. (Optional) Run LLM-as-a-Judge generation evaluation
# Ensure GOOGLE_API_KEY is set in .env
python 9_rag_generation_eval.py

# 7. Generate all paper figures (Figures 3, 4, 5, 6, 7, 8)
python generate_eval_figures.py
```

---

## 8. Verification Matrix (Expected Outputs)

When running `python 6_evaluate.py`, the terminal output will exactly match Table II & Table III in the paper:

```text
===============================================================================================
RETRIEVAL EVALUATION RESULTS (FiQA-2018, N=50 sampled queries, Seed 42)
===============================================================================================
Method              NDCG@10   MRR@10  Recall@10  Recall@50    P@1     P@5    Latency
-----------------------------------------------------------------------------------------------
BM25                  28.01    36.98      30.82      42.38   32.00   10.40     2.2 ms
Dense                 35.92    42.28      44.29      66.81   32.00   15.60    25.1 ms
Hybrid (RRF)          34.79    42.09      39.95      61.14   36.00   15.20    50.1 ms
Hybrid + Rerank       33.00    41.20      39.53      61.14   32.00   15.20   296.4 ms
===============================================================================================
```
