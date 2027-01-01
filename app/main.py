import logging
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.llm import synthesize_answer
from app.retriever import HybridRetriever

load_dotenv()
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "chunks.json"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings.json"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

retriever = HybridRetriever.from_files(CHUNKS_PATH, EMBEDDINGS_PATH)

app = FastAPI(
    title="Saudi Bilingual RAG API",
    version="0.3.0",
    description="Arabic + English hybrid RAG API (BM25 + Gemini embeddings RRF) with automated evals.",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


class Citation(BaseModel):
    id: str
    source: str
    lang: str
    score: float
    text: str


class AskResponse(BaseModel):
    question: str
    grounded: bool
    mode: str
    retrieval_mode: str
    answer: str
    citations: list[Citation]
    latency_ms: float


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "docs_indexed": len(retriever.docs),
        "embeddings_loaded": len(retriever.embeddings),
    }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    start = time.perf_counter()
    hits, retrieval_mode = retriever.search(payload.question, top_k=payload.top_k)

    if not hits:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return AskResponse(
            question=payload.question,
            grounded=False,
            mode="refusal",
            retrieval_mode=retrieval_mode,
            answer="No relevant passage found in the knowledge base.",
            citations=[],
            latency_ms=latency_ms,
        )

    mode = "extractive"
    answer: str | None = None
    try:
        answer = synthesize_answer(payload.question, hits)
        if answer:
            mode = "gemini-rag"
    except Exception as exc:
        logger.warning("Gemini synthesis failed; falling back to extractive mode: %s", exc)

    if not answer:
        top = hits[0]
        answer = f"{top['text']} [{top['source']}]"

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return AskResponse(
        question=payload.question,
        grounded=True,
        mode=mode,
        retrieval_mode=retrieval_mode,
        answer=answer,
        citations=[Citation(**h) for h in hits],
        latency_ms=latency_ms,
    )
