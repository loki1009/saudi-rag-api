import time
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.retriever import BM25Retriever

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_docs.json"
retriever = BM25Retriever.from_json(DATA_PATH)

app = FastAPI(
    title="Saudi Bilingual RAG API",
    version="0.1.0",
    description="Arabic + English grounded retrieval API with automated evals.",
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
    answer: str
    citations: list[Citation]
    latency_ms: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "docs_indexed": len(retriever.docs)}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    start = time.perf_counter()
    hits = retriever.search(payload.question, top_k=payload.top_k)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    if not hits:
        return AskResponse(
            question=payload.question,
            grounded=False,
            answer="No relevant passage found in the knowledge base.",
            citations=[],
            latency_ms=latency_ms,
        )

    # shortcut: extractive top passage for Milestone 1; wire Gemini free API synthesis in Milestone 2.
    top = hits[0]
    answer = f"{top['text']} [{top['source']}]"
    return AskResponse(
        question=payload.question,
        grounded=True,
        answer=answer,
        citations=[Citation(**h) for h in hits],
        latency_ms=latency_ms,
    )
