import json
import time
from pathlib import Path

from app.retriever import BM25Retriever

ROOT = Path(__file__).resolve().parent.parent
retriever = BM25Retriever.from_json(ROOT / "data" / "sample_docs.json")
cases = json.loads((ROOT / "evals" / "golden_set.json").read_text(encoding="utf-8"))

in_domain = [c for c in cases if c["expected_id"] is not None]
out_of_domain = [c for c in cases if c["expected_id"] is None]

top1_hits = 0
top3_hits = 0
refusal_hits = 0
latencies_ms: list[float] = []

for case in in_domain:
    start = time.perf_counter()
    results = retriever.search(case["question"], top_k=3)
    latencies_ms.append((time.perf_counter() - start) * 1000)

    ids = [r["id"] for r in results]
    if ids and ids[0] == case["expected_id"]:
        top1_hits += 1
    if case["expected_id"] in ids:
        top3_hits += 1

for case in out_of_domain:
    start = time.perf_counter()
    results = retriever.search(case["question"], top_k=3)
    latencies_ms.append((time.perf_counter() - start) * 1000)
    if not results:
        refusal_hits += 1

latencies_ms.sort()
p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
n_in = len(in_domain)
n_out = len(out_of_domain)

print(f"Total eval cases:  {len(cases)} ({n_in} in-domain, {n_out} out-of-domain)")
print(f"Recall@1:          {top1_hits}/{n_in} ({top1_hits / n_in:.0%})")
print(f"Recall@3:          {top3_hits}/{n_in} ({top3_hits / n_in:.0%})")
print(f"Refusal accuracy:  {refusal_hits}/{n_out} ({refusal_hits / n_out:.0%})")
print(f"p95 latency:       {p95:.2f} ms")

assert top3_hits / n_in >= 0.90, f"Recall@3 dropped below 90%: {top3_hits}/{n_in}"
assert refusal_hits == n_out, f"Out-of-domain refusal failed: {refusal_hits}/{n_out}"
