import json
import math
import re
from collections import Counter
from pathlib import Path

ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
TOKEN_PATTERN = re.compile(r"[a-z0-9\u0621-\u064A]+")
# Strip common Arabic prefixes/al- so queries like "الاجازة" match "إجازة".
ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "not",
    "of", "on", "or", "that", "the", "this", "to", "what", "when", "with",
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


class BM25Retriever:
    """Lightweight bilingual (Arabic + English) BM25 retriever.

    shortcut: in-memory JSON index; upgrade to PostgreSQL + pgvector hybrid search in Milestone 2.
    """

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
