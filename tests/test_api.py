from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_ui_serves_html() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "Saudi Bilingual RAG" in res.text


def test_health() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["docs_indexed"] >= 30


def test_english_retrieval_extractive_fallback(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = client.post("/ask", json={"question": "How many days is annual leave in Saudi labor law?", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is True
    assert body["mode"] == "extractive"
    assert body["retrieval_mode"] == "bm25"
    assert body["citations"][0]["id"] == "ksa-labor-annual-leave"


def test_arabic_retrieval_with_normalization(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = client.post("/ask", json={"question": "كم مده الاجازه السنويه في نظام العمل؟", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is True
    assert body["citations"][0]["id"] == "ksa-labor-annual-leave-ar"


def test_gemini_rag_synthesis_mode(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fake_answer = "Annual leave is at least 21 days, increasing to 30 days after 5 years [Saudi Labor Law (Art. 109 — Annual Leave)]."
    with patch("app.main.synthesize_answer", return_value=fake_answer) as mock_llm:
        res = client.post("/ask", json={"question": "How long is annual leave?", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is True
    assert body["mode"] == "gemini-rag"
    assert body["answer"] == fake_answer
    assert mock_llm.called


def test_gemini_error_falls_back_gracefully(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with patch("app.main.synthesize_answer", side_effect=RuntimeError("network timeout")):
        res = client.post("/ask", json={"question": "How many working hours in Ramadan?", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is True
    assert body["mode"] == "extractive"


def test_out_of_domain_refusal(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = client.post("/ask", json={"question": "quantum entanglement mars rover recipe", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is False
    assert body["mode"] == "refusal"
    assert body["citations"] == []


def test_invalid_empty_question_rejected() -> None:
    res = client.post("/ask", json={"question": ""})
    assert res.status_code == 422
