# Saudi Bilingual RAG API (`saudi-rag-api`)

A production-structured **Arabic + English Retrieval-Augmented Generation (RAG) API** built with FastAPI, bilingual BM25 retrieval (with Arabic diacritic/Alef/Ta-Marbuta normalization), automated retrieval evaluation, Docker packaging, and GitHub Actions CI.

## Architecture (Milestone 1 — Baseline)

```
Client Question (AR / EN)
        │
        ▼
FastAPI (/ask) + Pydantic Validation
        │
        ▼
Bilingual Normalizer + BM25 Retriever (data/sample_docs.json)
        │
        ├── score == 0 ──► Grounded Fallback ("No relevant passage found")
        └── score  > 0 ──► Cited Extractive Response + Latency Telemetry
```

## Baseline Eval Metrics (Milestone 1)

Measured via `uv run python -m evals.run_eval` against the 10-case bilingual golden set (`evals/golden_set.json`):

| Metric | Milestone 1 (BM25 Baseline) | Target (Milestone 2: Hybrid + Gemini) |
| :--- | :--- | :--- |
| Golden Set Size | 10 cases (5 EN, 5 AR) | 50–100 cases (full official docs) |
| Recall@1 | **100%** (10/10) | >= 90% on harder paraphrase queries |
| Recall@3 | **100%** (10/10) | >= 95% |
| p95 Retrieval Latency | **0.01 ms** (in-memory) | < 150 ms (PostgreSQL + `pgvector`) |
| Unit & Contract Tests | **5/5 passing** (`pytest`) | + LLM faithfulness evals |

## Quickstart

Requires [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -v
uv run python -m evals.run_eval
uv run uvicorn app.main:app --reload
```

Open interactive API docs at `http://127.0.0.1:8000/docs`, or test with `curl`:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "كم مدة الإجازة السنوية؟", "top_k": 3}'
```

### Run with Docker

```bash
docker build -t saudi-rag-api .
docker run -p 8000:8000 saudi-rag-api
```

## Known Limitations & Failure Modes (Milestone 1)
- **Lexical matching only:** BM25 misses synonyms or cross-lingual queries (e.g., asking in English when only an Arabic passage exists). *Planned fix: hybrid dense (`BGE-M3` / `multilingual-e5`) + BM25 search in PostgreSQL `pgvector`.*
- **Extractive answers only:** Returns the top cited passage rather than a synthesized answer. *Planned fix: grounded synthesis via Google Gemini API free tier with strict citation guardrails.*
- **Small starter corpus:** Currently uses 10 bilingual summary passages (`data/sample_docs.json`) to establish a clean baseline before ingesting full official PDFs.

## Roadmap
- [x] **Milestone 1:** FastAPI + Pydantic API, Arabic/English normalizer + BM25 retriever, `pytest` suite, automated Recall@k evals, `Dockerfile`, GitHub Actions CI.
- [ ] **Milestone 2:** Ingest full Saudi Labor Law / SDAIA PDFs + Google Gemini API grounded answer synthesis + LLM-as-a-judge faithfulness evals.
- [ ] **Milestone 3:** PostgreSQL + `pgvector` hybrid retrieval + deploy live on Azure Container Apps / Hugging Face Spaces.
