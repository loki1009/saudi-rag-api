import json
import logging
import math
import re
from collections import Counter
from pathlib import Path

from app.ingest import embed_text

logger = logging.getLogger(__name__)

ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
TOKEN_PATTERN = re.compile(r"[a-z0-9\u0621-\u064A]+")
# Strip common Arabic prefixes/al- so queries like "الاجازة" match "إجازة".
ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "not",
    "of", "on", "or", "that", "the", "this", "to", "what", "when", "with",
    "you", "your", "still", "get", "have", "must", "will",
    "في", "من", "علي", "عن", "الي", "ما", "كم", "هل", "او", "و", "ان",
    "لا", "كل", "هذا", "هذه", "التي", "الذي", "بين", "لو", "اذا", "مع",
})


def normalize_text(text: str) -> str:
    text = ARABIC_DIACRITICS.sub("", text.lower())
    text = re.sub(r"[أإآ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    return text


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in TOKEN_PATTERN.findall(normalize_text(text)):
        if tok in STOPWORDS:
            continue
        for prefix in ARABIC_PREFIXES:
            if tok.startswith(prefix) and len(tok) - len(prefix) >= 3:
                tok = tok[len(prefix):]
                break
        if tok not in STOPWORDS:
            tokens.append(tok)
    return tokens


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


class BM25Retriever:
    """Lightweight bilingual (Arabic + English) BM25 retriever."""

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(f"{d['source']} {d['text']}") for d in docs]
        self.doc_freqs = [Counter(toks) for toks in self.doc_tokens]
        self.avg_len = (
            sum(len(t) for t in self.doc_tokens) / len(self.doc_tokens)
            if self.doc_tokens
            else 1.0
        )
        df: Counter[str] = Counter()
        for freqs in self.doc_freqs:
            for term in freqs:
                df[term] += 1
        n = len(docs)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    @classmethod
    def from_json(cls, path: Path) -> "BM25Retriever":
        docs = json.loads(path.read_text(encoding="utf-8"))
        return cls(docs)

    def search(self, query: str, top_k: int = 3, min_score: float = 0.5) -> list[dict]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scored = []
        for doc, toks, freqs in zip(self.docs, self.doc_tokens, self.doc_freqs):
            doc_len = len(toks) or 1
            score = 0.0
            for term in q_tokens:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_len))
                score += idf * (tf * (self.k1 + 1)) / denom
            if score >= min_score:
                scored.append({**doc, "score": round(score, 4)})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


class HybridRetriever:
    """BM25 + dense multilingual cosine similarity combined via Reciprocal Rank Fusion (RRF).

    shortcut: in-memory normalized embeddings JSON; swap to PostgreSQL + pgvector once corpus exceeds ~50k chunks.
    """

    def __init__(self, docs: list[dict], embeddings: dict[str, list[float]] | None = None) -> None:
        self.docs = docs
        self.doc_by_id = {d["id"]: d for d in docs}
        self.bm25 = BM25Retriever(docs)
        self.embeddings = embeddings or {}

    @classmethod
    def from_files(cls, chunks_path: Path, embeddings_path: Path | None = None) -> "HybridRetriever":
        docs = json.loads(chunks_path.read_text(encoding="utf-8"))
        embeddings: dict[str, list[float]] = {}
        if embeddings_path and embeddings_path.exists():
            embeddings = json.loads(embeddings_path.read_text(encoding="utf-8"))
        return cls(docs, embeddings)

    def _vector_search(self, query: str, top_k: int = 8, min_cosine: float = 0.62) -> list[dict] | None:
        if not self.embeddings:
            return None
        try:
            q_vec = embed_text(query, task_type="RETRIEVAL_QUERY")
        except Exception as exc:
            logger.warning("Query embedding failed; falling back to BM25: %s", exc)
            return None
        if q_vec is None:
            return None

        scored = []
        for doc_id, vec in self.embeddings.items():
            sim = cosine_similarity(q_vec, vec)
            if sim >= min_cosine and doc_id in self.doc_by_id:
                scored.append({**self.doc_by_id[doc_id], "score": round(sim, 4)})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def search(self, query: str, top_k: int = 3, use_hybrid: bool = True) -> tuple[list[dict], str]:
        bm25_hits = self.bm25.search(query, top_k=8)
        vec_hits = self._vector_search(query, top_k=8) if use_hybrid else None

        if vec_hits is None:
            return bm25_hits[:top_k], "bm25"

        # Reciprocal Rank Fusion (k=60) blends lexical precision with multilingual semantic recall.
        rrf_scores: dict[str, float] = {}
        for rank, item in enumerate(bm25_hits, start=1):
            rrf_scores[item["id"]] = rrf_scores.get(item["id"], 0.0) + 1.0 / (60 + rank)
        for rank, item in enumerate(vec_hits, start=1):
            rrf_scores[item["id"]] = rrf_scores.get(item["id"], 0.0) + 1.0 / (60 + rank)

        ranked_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:top_k]
        results = [
            {**self.doc_by_id[doc_id], "score": round(rrf_scores[doc_id], 4)}
            for doc_id in ranked_ids
        ]
        return results, "hybrid-rrf"
