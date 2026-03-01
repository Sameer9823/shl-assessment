# SHL Assessment Recommendation System

An intelligent RAG-based system that recommends relevant SHL Individual Test Solutions given a natural language query or job description.

## Architecture

```
Query/JD/URL → LLM Query Expander → Vector Search (ChromaDB) → Domain Balance + MMR → FastAPI → JSON
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
playwright install chromium
```

### 2. Set API Keys
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 3. Scrape SHL Catalog
```bash
python scripts/run_scraper.py
# Outputs: data/assessments.json (≥377 individual test solutions)
```

### 4. Build Vector Index
```bash
python scripts/build_index.py
# Builds: chroma_db/ (ChromaDB persistent store)
```

### 5. Start API
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Test the API
```bash
# Health check
curl http://localhost:8000/health

# Recommendation
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"query": "Java developer who collaborates with business teams"}'
```

### 7. Open Frontend
Open `frontend/index.html` in your browser (or serve with `python -m http.server 3000` from the frontend folder).

## Evaluation

```bash
# Evaluate on labeled train set
python scripts/run_evaluation.py

# Generate test set predictions CSV
python evaluation/generate_predictions.py
```

## Run Tests
```bash
pytest tests/ -v
```

## Docker
```bash
docker-compose up --build
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check → `{"status": "healthy"}` |
| POST | `/recommend` | Recommend assessments for a query |

### POST /recommend

**Request:**
```json
{"query": "Natural language query or job description text or URL"}
```

**Response:**
```json
{
  "recommended_assessments": [
    {
      "url": "https://www.shl.com/...",
      "name": "Assessment Name",
      "adaptive_support": "Yes",
      "description": "...",
      "duration": 30,
      "remote_support": "Yes",
      "test_type": ["Knowledge & Skills"]
    }
  ]
}
```

## Project Structure

```
shl-recommender/
├── scraper/          # Playwright-based SHL catalog scraper
├── pipeline/         # Embedder, Retriever, QueryExpander, Reranker, Recommender
├── api/              # FastAPI app, routes, models, URL fetcher
├── evaluation/       # Metrics, evaluation runner, prediction generator
├── scripts/          # CLI entry points
├── tests/            # Unit + integration tests
├── frontend/         # Single-page web UI
├── configs/          # config.yaml
└── docs/             # Approach document
```
