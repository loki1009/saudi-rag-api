import json
import math
import os
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_docs"
CHUNKS_PATH = ROOT / "data" / "chunks.json"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings.json"

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 256
EMBED_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBED_MODEL}:embedContent"


def chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def parse_markdown_docs(raw_dir: Path = RAW_DIR) -> list[dict]:
    chunks: list[dict] = []
    for md_file in sorted(raw_dir.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        for block in content.split("\n## "):
            if not block.strip() or block.lstrip().startswith("# "):
                continue
            lines = block.strip().splitlines()
            header = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
            parts = [p.strip() for p in header.split("|")]
            if len(parts) < 3 or not body:
                continue
            base_id, lang, source = parts[0], parts[1], parts[2]
            pieces = chunk_text(body)
            for idx, piece in enumerate(pieces):
                chunk_id = base_id if len(pieces) == 1 else f"{base_id}-p{idx + 1}"
                chunks.append(
                    {
                        "id": chunk_id,
                        "source": source,
                        "lang": lang,
                        "file": md_file.name,
                        "text": piece,
                    }
                )
    return chunks


def embed_text(text: str, task_type: str = "RETRIEVAL_DOCUMENT", timeout_s: float = 15.0) -> list[float] | None:
    """Embed text using Google Gemini gemini-embedding-001 (Matryoshka 256-dim, L2-normalized)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    payload = {
        "model": f"models/{EMBED_MODEL}",
        "content": {"parts": [{"text": text}]},
        "taskType": task_type,
        "outputDimensionality": EMBED_DIM,
    }
    req = urllib.request.Request(
        EMBED_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        vec = json.loads(resp.read().decode("utf-8"))["embedding"]["values"]
    norm = math.sqrt(math.fsum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def build_index() -> None:
    chunks = parse_markdown_docs()
    CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(chunks)} chunks -> {CHUNKS_PATH.relative_to(ROOT)}")

    if not os.getenv("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY not set; skipping embedding generation.")
        return

    vectors: dict[str, list[float]] = {}
    for chunk in chunks:
        vec = embed_text(f"{chunk['source']}\n{chunk['text']}", task_type="RETRIEVAL_DOCUMENT")
        if vec is not None:
            vectors[chunk["id"]] = vec
    EMBEDDINGS_PATH.write_text(json.dumps(vectors), encoding="utf-8")
    print(f"Wrote {len(vectors)} normalized {EMBED_DIM}-dim embeddings -> {EMBEDDINGS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    build_index()
