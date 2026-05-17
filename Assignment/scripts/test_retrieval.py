"""Offline retrieval-only sanity check (no Gemini, no FastAPI).

For each trace: build a synthetic query from the concatenated user messages, retrieve
top-20 from the hybrid retriever, and check coverage of the expected shortlist URLs.
This isolates retrieval quality from agent/LLM behavior.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent import ANCHOR_URLS, CANDIDATE_K  # noqa: E402
from app.catalog import catalog_by_url  # noqa: E402
from app.retriever import get_retriever  # noqa: E402

TRACES = Path(__file__).resolve().parents[1] / "data" / "traces.json"


def main() -> int:
    retriever = get_retriever()
    by_url = catalog_by_url()
    anchor_entries = [by_url[u] for u in ANCHOR_URLS if u in by_url]
    traces = json.loads(TRACES.read_text())
    recalls = []
    for t in traces:
        query = t["user_facts"]
        retrieved = retriever.search(query, k=CANDIDATE_K)
        # Mirror what agent.py builds: retrieval ∪ anchors
        combined = {e["url"]: e for e in retrieved}
        for a in anchor_entries:
            combined.setdefault(a["url"], a)
        top_urls = set(combined)
        expected = {r["url"] for r in t["expected_shortlist"]}
        hit = top_urls & expected
        recall = len(hit) / len(expected) if expected else 0.0
        recalls.append(recall)
        missed = sorted(expected - top_urls)
        print(f"{t['id']:4s}  recall@{len(top_urls)}={recall:.2f}  hits={len(hit)}/{len(expected)}"
              + (f"  missed={[m.split('/view/')[1].rstrip('/') for m in missed]}" if missed else ""))
    print(f"\nMean retrieval recall over candidate pool: {statistics.mean(recalls):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
