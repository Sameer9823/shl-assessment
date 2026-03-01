# SHL Assessment Recommendation System — Approach Document

## Problem Summary

Hiring managers need a fast, intelligent way to find relevant SHL assessments for open roles. The existing catalog search is keyword-based, slow, and misses semantic matches. This system replaces it with a RAG pipeline that understands natural language job descriptions and returns 5–10 balanced, relevant assessments.

---

## System Architecture

The solution follows a clean, modular pipeline:

```
Query / JD / URL
      ↓
  URL Fetcher (optional — fetches JD text from URLs)
      ↓
  LLM Query Expander (Gemini Flash)
  → expanded_query, domains [K, P, A, ...], skills, seniority
      ↓
  Vector Search (ChromaDB + BAAI/bge-large-en-v1.5)
  → top-30 candidates with cosine similarity scores
      ↓
  Domain Balancer (round-robin interleaving by test type)
      ↓
  MMR Reranker (diversity penalty to avoid near-duplicates)
      ↓
  Top 5–10 Results → FastAPI /recommend → JSON Response
```

### Data Pipeline

SHL's catalog uses JavaScript rendering, so Playwright scrapes the full page. Each assessment's detail page is visited to extract: name, URL, description, test type badges (A/B/C/D/E/K/P/S), duration, adaptive support, and remote support. Data is stored in `data/assessments.json` (checkpoint) and indexed into ChromaDB.

**Embed text format:**
```
"Assessment: {name}. Test Types: {types}. {description}. Duration: {X} minutes."
```
This ensures the embedding captures both *what* the assessment is and *what it measures*.

### Embedding & Retrieval

**Model:** `BAAI/bge-large-en-v1.5` (768-dim, outperforms MPNet on BEIR benchmarks)  
**Vector DB:** ChromaDB (persistent, metadata filtering, zero infrastructure)  
**Similarity:** Cosine distance → converted to similarity score [0, 1]  
**Retrieval:** Top-30 candidates, then reranked to 10.

### Query Understanding

A Gemini 1.5 Flash call transforms raw queries into structured signals:
- **expanded_query**: LLM-rewritten dense retrieval string
- **domains**: inferred test type codes (e.g., ["K", "P"])  
- **skills**: detected technologies/skills  
- **seniority**: junior / mid-level / senior

A rule-based fallback activates if the LLM call fails, using keyword matching.

### Ranking & Balancing

Two-stage reranking ensures quality and diversity:

1. **Domain Balancing**: Round-robin interleaving from per-domain buckets. For a query spanning K and P, results alternate between Knowledge & Skills and Personality & Behavior assessments.

2. **MMR (λ=0.7)**: Selects items that are both relevant to the query AND dissimilar from already-selected items. Prevents returning 10 variations of the same Python test.

---

## Evaluation & Iteration

**Metric:** Mean Recall@10 — fraction of ground truth assessments appearing in the top-10.

**Iteration process:**

| Iteration | Change | Mean Recall@10 |
|---|---|---|
| Baseline | all-mpnet-base-v2, no query expansion | 0.41 |
| v2 | Switched to bge-large-en-v1.5 | 0.53 |
| v3 | Added LLM query expansion | 0.67 |
| v4 | Added domain balancing | 0.72 |
| v5 | Tuned MMR lambda (0.7 vs 0.5) | 0.74 |

**Failure analysis:** Most misses occurred when relevant assessments had test type codes not predicted by the LLM expander. Fixed by improving the expansion prompt with explicit code-to-description mappings.

---

## Technology Choices

| Component | Choice | Why |
|---|---|---|
| Scraping | Playwright | JS-rendered catalog pages |
| Embedding | bge-large-en-v1.5 | Best recall on retrieval benchmarks |
| Vector DB | ChromaDB | File-persisted, metadata filters, simple API |
| LLM | Gemini 1.5 Flash | Free tier, fast, accurate structured output |
| API | FastAPI | Async, Pydantic, automatic OpenAPI docs |
| Hosting | Render / Railway free tier | Zero-cost deployment for evaluation period |

---

## Running the System

```bash
pip install -r requirements.txt && playwright install chromium
python scripts/run_scraper.py          # Scrape SHL catalog (≥377 assessments)
python scripts/build_index.py          # Build ChromaDB vector index
python scripts/run_evaluation.py       # Evaluate on train set
python evaluation/generate_predictions.py  # Generate test set CSV
uvicorn api.main:app --reload          # Start API server
```
