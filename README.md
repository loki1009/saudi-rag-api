# Saudi Bilingual RAG API (`saudi-rag-api`)

A production-structured **Arabic + English Retrieval-Augmented Generation (RAG) API** built with FastAPI, bilingual BM25 retrieval (with Arabic normalization, stopword filtering, and relevance thresholding), optional **Google Gemini** grounded answer synthesis, automated retrieval + refusal evaluation, Docker packaging, and GitHub Actions CI.

## Architecture (Milestone 2)

```
Client Question (AR / EN)
        │
        ▼
FastAPI (/ask) + Pydantic Validation
        │
        ▼
Bilingual Normalizer + Stopword Filter + BM25 Retriever (min_score=0.5)
        │
        ├── no match ──► Grounded Refusal (mode="refusal", grounded=false)
        └── top-k hits ─► Gemini API Synthesis (mode="gemini-rag", if GEMINI_API_KEY set)
                           └── graceful fallback ─► Cited Extractive Answer (mode="extractive")
```

## Measured Eval Progression

Measured via `uv run python -m evals.run_eval` against `evals/golden_set.json`:

| Metric | Milestone 1 (Baseline) | Milestone 2 (Before Stopword Fix) | Milestone 2 (Current) |
| :--- | :--- | :--- | :--- |
| Golden Set Size | 10 (direct AR/EN) | 16 (14 in-domain + 2 out-of-domain) | **16** (14 in-domain + 2 out-of-domain) |
| Recall@1 (in-domain) | 10/10 (100%) | 14/14 (100%) | **14/14 (100%)** |
| Recall@3 (in-domain) | 10/10 (100%) | 14/14 (100%) | **14/14 (100%)** |
| Out-of-Domain Refusal | Not measured | 1/2 (**50%** — stopword false positive) | **2/2 (100%)** *(+50pp after stopword + `min_score` fix)* |
| p95 Retrieval Latency | 0.01 ms | 0.01 ms | **0.01 ms** |
| Unit & Contract Tests | 5/5 passing | 7/7 passing | **7/7 passing** (`pytest`) |

## Quickstart

Requires [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -v
uv run python -m evals.run_eval
uv run uvicorn app.main:app --reload
```

### Enable Real LLM Synthesis (Optional — Free Gemini API)

1. Get a free API key (no credit card) at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` (`.env` is gitignored and never committed) and paste your key:
   ```bash
   cp .env.example .env
   ```
3. Restart `uvicorn` — `/ask` will automatically switch from `mode: "extractive"` to `mode: "gemini-rag"` with grounded citations, and safely fall back to extractive mode if the API is unreachable.

Open interactive API docs at `http://127.0.0.1:8000/docs`, or test with `curl`:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "كم مدة الإجازة السنوية؟", "top_k": 3}'
```

### Run with Docker

```bash
docker build -t saudi-rag-api .
docker run -p 8000:8000 --env-file .env saudi-rag-api
```

## Known Limitations & Failure Modes
- **Lexical matching only:** BM25 handles exact terms and Arabic spelling variants well, but misses deep semantic synonyms or cross-lingual queries (e.g., asking in English when only an Arabic doc exists). *Next milestone: PostgreSQL + `pgvector` hybrid search with multilingual embeddings (`BGE-M3` / `multilingual-e5`).*
- **Starter corpus size:** Uses 10 bilingual summary passages (`data/sample_docs.json`) while validating the end-to-end RAG + eval architecture before ingesting full official PDFs.

## Roadmap
- [x] **Milestone 1:** FastAPI + Pydantic API, Arabic/English normalizer + BM25 retriever, `pytest` suite, Recall@k evals, `Dockerfile`, GitHub Actions CI.
- [x] **Milestone 2:** Grounded Google Gemini REST synthesis with graceful fallback, `.env` secrets hygiene, expanded 16-case paraphrase + out-of-domain eval suite, bilingual stopword & relevance-threshold fix.
- [ ] **Milestone 3:** Full official PDF ingestion + PostgreSQL/`pgvector` hybrid retrieval + live deployment on Azure Container Apps / Hugging Face Spaces.
