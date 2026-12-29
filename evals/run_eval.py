import json
import time
from pathlib import Path

from app.retriever import BM25Retriever

ROOT = Path(__file__).resolve().parent.parent
retriever = BM25Retriever.from_json(ROOT / "data" / "sample_docs.json")
cases = json.loads((ROOT / "evals" / "golden_set.json").read_text(encoding="utf-8"))

top1_hits = 0
top3_hits = 0
latencies_ms: list[float] = []

for case in cases:
    start = time.perf_counter()
    results = retriever.search(case["question"], top_k=3)
    latencies_ms.append((time.perf_counter() - start) * 1000)

    ids = [r["id"] for r in results]
    if ids and ids[0] == case["expected_id"]:
        top1_hits += 1
    if case["expected_id"] in ids:
        top3_hits += 1

latencies_ms.sort()
p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
n = len(cases)

print(f"Eval cases: {n}")
print(f"Recall@1:   {top1_hits}/{n} ({top1_hits / n:.0%})")
print(f"Recall@3:   {top3_hits}/{n} ({top3_hits / n:.0%})")
print(f"p95 latency: {p95:.2f} ms")

assert top3_hits / n >= 0.90, f"Recall@3 dropped below 90%: {top3_hits}/{n}"
