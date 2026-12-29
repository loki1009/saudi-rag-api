import json
import os
import urllib.error
import urllib.request

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
VERTEX_EXPRESS_BASE = "https://aiplatform.googleapis.com/v1/publishers/google/models"
DEFAULT_MODEL = "gemini-2.5-flash"


def build_rag_prompt(question: str, citations: list[dict]) -> str:
    context = "\n\n".join(
        f"[{c['source']}]\n{c['text']}" for c in citations
    )
    return (
        "You are a precise Saudi regulations & AI assistant.\n"
        "Answer the user's question using ONLY the provided passages.\n"
        "Rules:\n"
        "1. Reply in the same language as the user's question (Arabic or English).\n"
        "2. Cite the exact source in square brackets, e.g. [Saudi Labor Law (Summary — Art. 109)].\n"
        "3. If the passages do not contain the answer, say clearly that the knowledge base does not cover it.\n"
        "4. Keep the answer concise (1-3 sentences).\n\n"
        f"Passages:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def synthesize_answer(question: str, citations: list[dict], timeout_s: float = 15.0) -> str | None:
    """Call Google Gemini REST API using x-goog-api-key header (never in URL).

    Returns None when GEMINI_API_KEY is unset so local/CI runs fall back cleanly to extractive mode.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    # Vertex AI Express Mode keys start with "AQ." and use the global aiplatform endpoint.
    base = VERTEX_EXPRESS_BASE if api_key.startswith("AQ.") else GEMINI_API_BASE
    url = f"{base}/{model}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": build_rag_prompt(question, citations)}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 256},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    candidates = data.get("candidates") or []
    if not candidates:
        return None
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    return text or None
