import logging
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.llm import synthesize_answer
from app.retriever import BM25Retriever

load_dotenv()
logger = logging.getLogger(__name__)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_docs.json"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
retriever = BM25Retriever.from_json(DATA_PATH)

app = FastAPI(
    title="Saudi Bilingual RAG API",
    version="0.2.0",
    description="Arabic + English grounded RAG API with Gemini synthesis and automated evals.",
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
    answer: str
    citations: list[Citation]
    latency_ms: float


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "docs_indexed": len(retriever.docs)}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    start = time.perf_counter()
    hits = retriever.search(payload.question, top_k=payload.top_k)

    if not hits:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return AskResponse(
            question=payload.question,
            grounded=False,
            mode="refusal",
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
        answer=answer,
        citations=[Citation(**h) for h in hits],
        latency_ms=latency_ms,
    )
