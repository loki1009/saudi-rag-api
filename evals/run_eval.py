import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from app.retriever import HybridRetriever

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
retriever = HybridRetriever.from_files(ROOT / "data" / "chunks.json", ROOT / "data" / "embeddings.json")
cases = json.loads((ROOT / "evals" / "golden_set.json").read_text(encoding="utf-8"))

in_domain = [c for c in cases if c["expected_id"] is not None]
out_of_domain = [c for c in cases if c["expected_id"] is None]


def evaluate(use_hybrid: bool) -> dict:
    top1_hits = 0
    top3_hits = 0
    refusal_hits = 0
    latencies_ms: list[float] = []

    for case in in_domain:
        start = time.perf_counter()
        results, _ = retriever.search(case["question"], top_k=3, use_hybrid=use_hybrid)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        ids = [r["id"] for r in results]
        if ids and ids[0] == case["expected_id"]:
            top1_hits += 1
        if case["expected_id"] in ids:
            top3_hits += 1

    for case in out_of_domain:
        start = time.perf_counter()
        results, _ = retriever.search(case["question"], top_k=3, use_hybrid=use_hybrid)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        if not results:
            refusal_hits += 1

    latencies_ms.sort()
    p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
    return {
        "top1": top1_hits,
        "top3": top3_hits,
        "n_in": len(in_domain),
        "refusal": refusal_hits,
        "n_out": len(out_of_domain),
        "p95_ms": p95,
    }


bm25 = evaluate(use_hybrid=False)
print("=== BM25-Only Baseline ===")
print(f"Total cases:       {len(cases)} ({bm25['n_in']} in-domain, {bm25['n_out']} out-of-domain)")
print(f"Recall@1:          {bm25['top1']}/{bm25['n_in']} ({bm25['top1'] / bm25['n_in']:.1%})")
print(f"Recall@3:          {bm25['top3']}/{bm25['n_in']} ({bm25['top3'] / bm25['n_in']:.1%})")
print(f"Refusal accuracy:  {bm25['refusal']}/{bm25['n_out']} ({bm25['refusal'] / bm25['n_out']:.0%})")
print(f"p95 latency:       {bm25['p95_ms']:.2f} ms")

assert bm25["top3"] / bm25["n_in"] >= 0.80, f"BM25 Recall@3 too low: {bm25['top3']}/{bm25['n_in']}"
assert bm25["refusal"] == bm25["n_out"], f"BM25 refusal failed: {bm25['refusal']}/{bm25['n_out']}"

if os.getenv("GEMINI_API_KEY", "").strip() and retriever.embeddings:
    hybrid = evaluate(use_hybrid=True)
    print("\n=== Hybrid RRF (BM25 + Gemini Embeddings) ===")
    print(f"Recall@1:          {hybrid['top1']}/{hybrid['n_in']} ({hybrid['top1'] / hybrid['n_in']:.1%})")
    print(f"Recall@3:          {hybrid['top3']}/{hybrid['n_in']} ({hybrid['top3'] / hybrid['n_in']:.1%})")
    print(f"Refusal accuracy:  {hybrid['refusal']}/{hybrid['n_out']} ({hybrid['refusal'] / hybrid['n_out']:.0%})")
    print(f"p95 latency:       {hybrid['p95_ms']:.2f} ms")
    assert hybrid["top3"] >= bm25["top3"], "Hybrid Recall@3 regressed below BM25"
    assert hybrid["refusal"] == hybrid["n_out"], f"Hybrid refusal failed: {hybrid['refusal']}/{hybrid['n_out']}"
