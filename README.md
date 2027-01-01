# Saudi Bilingual Hybrid RAG API (`saudi-rag-api`)

**[Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/0LOKI0/saudi-rag-api)**

A production-structured **Arabic + English Hybrid RAG API** with a zero-dependency web UI, structured document ingestion & chunking, **BM25 + Google Gemini multilingual embeddings fused via Reciprocal Rank Fusion (RRF)**, grounded Gemini synthesis with refusal guardrails, 30-case automated evaluation, Docker packaging, and GitHub Actions CI.

## Architecture (Milestone 3)

```
Markdown Docs (Saudi Labor Law, SDAIA AI Ethics + PDPL, Saudi Cloud & NCA CCC)
        │  uv run python -m app.ingest
        ▼
32 Bilingual Chunks (data/chunks.json) + 256-dim Normalized Embeddings (data/embeddings.json)
        │
        ▼
Client Question (AR / EN) ──► FastAPI (/ask & Web UI at /) + Pydantic Validation
        │
        ├──► Bilingual BM25 (Arabic normalization + stopwords + min_score)
        ├──► Cosine Similarity (gemini-embedding-001, 256-dim, min_cosine=0.62)
        │
        ▼  Reciprocal Rank Fusion (k=60)
        ├── no match ──► Grounded Refusal (mode="refusal", grounded=false)
        └── top-k hits ─► Gemini 3.5 Flash Lite Synthesis (mode="gemini-rag")
                           └── graceful fallback ─► Cited Extractive Answer (mode="extractive")
```

## Measured Eval Benchmarks (30-Case Bilingual Golden Set)

Measured via `uv run python -m evals.run_eval` against `evals/golden_set.json` (28 in-domain AR/EN direct & hard synonym/colloquial questions + 2 out-of-domain refusal cases):

| Metric | BM25-Only Baseline | Hybrid RRF (BM25 + Gemini Embeddings) | Trade-Off / Lift |
| :--- | :--- | :--- | :--- |
| Corpus Size | 32 chunks (3 bilingual docs) | 32 chunks + 256-dim vectors | Labor Law + SDAIA + Cloud/NCA |
| Recall@1 (in-domain) | 27/28 (**96.4%**) | 28/28 (**100.0%**) | **+3.6pp** on synonym/colloquial queries |
| Recall@3 (in-domain) | 28/28 (**100.0%**) | 28/28 (**100.0%**) | 100% top-3 retrieval |
| Out-of-Domain Refusal | 2/2 (**100%**) | 2/2 (**100%**) | Zero false-positive hallucinations |
| p95 Retrieval Latency | **0.02 ms** (local) | **551 ms** (remote query embed) | Quality vs. latency trade-off |
| Unit & Contract Tests | **8/8 passing** (`pytest`) | **8/8 passing** (`pytest`) | Automated on every push via CI |

*(Note: During Milestone 2, adding out-of-domain eval cases caught a real 50% false-positive failure caused by stopword overlap; adding bilingual stopword filtering + relevance thresholding lifted refusal accuracy from 50% → 100%.)*

## Quickstart

Requires [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -v
uv run python -m evals.run_eval
uv run uvicorn app.main:app --reload
```

Open the web UI at `http://127.0.0.1:8000` or interactive API docs at `http://127.0.0.1:8000/docs`.

### Enable Hybrid Embeddings & Gemini Answer Synthesis (Free Tier)

1. Get a free API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` (`.env` is gitignored and never committed) and add your key:
   ```bash
   cp .env.example .env
   ```
3. *(Optional)* Rebuild chunks & embeddings after editing `data/raw_docs/*.md`:
   ```bash
   uv run python -m app.ingest
   ```
4. Start the server — `/ask` automatically upgrades from `bm25` + `extractive` to `hybrid-rrf` + `gemini-rag`, with graceful fallback if the API is unreachable.

### Run with Docker (Cloud / Hugging Face Spaces / Render Ready)

```bash
docker build -t saudi-rag-api .
docker run -p 7860:7860 --env-file .env saudi-rag-api
```

## Known Limitations & Failure Modes
- **Remote embedding latency:** Hybrid mode adds ~500 ms per query for remote Gemini query embedding compared to sub-millisecond BM25. For ultra-low-latency workloads, caching frequent query embeddings or running a local multilingual model (`BGE-M3` / `multilingual-e5`) would cut p95 latency below 50 ms.
- **In-memory vector index:** Normalized 256-dim vectors in `data/embeddings.json` keep the container lightweight (<100 MB) and fast for small/medium corpora; for >50k chunks, migrate to PostgreSQL + `pgvector` HNSW indexing.
- **Educational summaries:** Source passages summarize key public provisions of Saudi Labor Law, SDAIA AI Ethics/PDPL, and Saudi Cloud/NCA cybersecurity guidelines for demonstration and should not replace formal legal or compliance advice.

## Milestones
- [x] **Milestone 1:** FastAPI + Pydantic API, Arabic/English normalizer + BM25 retriever, `pytest` suite, automated Recall@k evals, `Dockerfile`, GitHub Actions CI.
- [x] **Milestone 2:** Grounded Google Gemini synthesis (`gemini-3.5-flash-lite`) with graceful fallback, deterministic EN/AR reply language, bilingual stopword refusal fix, zero-dependency web UI at `GET /`.
- [x] **Milestone 3:** Structured Markdown ingestion & chunker (`app/ingest.py`), 32-chunk bilingual corpus, Hybrid RRF retrieval (BM25 + 256-dim Gemini embeddings), 30-case BM25 vs. Hybrid benchmark, cloud-ready `Dockerfile` (`PORT`).
