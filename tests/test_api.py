from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["docs_indexed"] >= 10


def test_english_retrieval() -> None:
    res = client.post("/ask", json={"question": "How many days is annual leave in Saudi labor law?", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is True
    assert body["citations"][0]["id"] == "ksa-labor-annual-leave"


def test_arabic_retrieval_with_normalization() -> None:
    # Uses un-hamzated "اجازه" and "السنويه" to verify Arabic normalization.
    res = client.post("/ask", json={"question": "كم مده الاجازه السنويه في نظام العمل؟", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is True
    assert body["citations"][0]["id"] == "ksa-labor-annual-leave-ar"


def test_out_of_domain_fallback() -> None:
    res = client.post("/ask", json={"question": "quantum entanglement mars rover recipe", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is False
    assert body["citations"] == []


def test_invalid_empty_question_rejected() -> None:
    res = client.post("/ask", json={"question": ""})
    assert res.status_code == 422
