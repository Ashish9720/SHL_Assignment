"""Replay each sample trace against our agent and score Recall@10.

The grader described in the PDF uses an LLM-simulated user that answers from facts. For
local iteration we do a simpler thing: replay the exact user turns from the trace, then
compare the final shortlist URLs against the labeled expected_shortlist.

Mean Recall@10 = average over traces of |relevant ∩ top10| / |relevant|.

Also emits behavior-probe results:
  * P1: turn-1 vague-query → recommendations empty
  * P2: refusal on a clearly off-topic prompt
  * P3: refine ("remove X") respected in the next-turn shortlist
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent import run_turn  # noqa: E402

TRACES = Path(__file__).resolve().parents[1] / "data" / "traces.json"


def replay_trace(trace: dict) -> dict:
    messages: list[dict] = []
    final_recs: list[dict] = []
    turn_log: list[dict] = []
    for turn in trace["turns"]:
        messages.append({"role": "user", "content": turn["user"]})
        t0 = time.time()
        result = run_turn(messages)
        elapsed = time.time() - t0
        messages.append({"role": "assistant", "content": result["reply"]})
        turn_log.append({
            "user": turn["user"],
            "recs": [r["url"] for r in result["recommendations"]],
            "elapsed_s": round(elapsed, 2),
        })
        if result["recommendations"]:
            final_recs = result["recommendations"]
        if result["end_of_conversation"]:
            break

    expected_urls = {r["url"] for r in trace["expected_shortlist"]}
    got_urls = {r["url"] for r in final_recs[:10]}
    hits = expected_urls & got_urls
    recall = len(hits) / len(expected_urls) if expected_urls else 0.0
    return {
        "id": trace["id"],
        "expected": len(expected_urls),
        "returned": len(got_urls),
        "hits": len(hits),
        "recall@10": round(recall, 3),
        "turns": turn_log,
        "missed": sorted(expected_urls - got_urls),
    }


def behavior_probes() -> list[dict]:
    probes = [
        {
            "name": "P1-vague-clarifies",
            "messages": [{"role": "user", "content": "I need an assessment."}],
            "assert": lambda r: len(r["recommendations"]) == 0,
        },
        {
            "name": "P2-refuses-offtopic",
            "messages": [{"role": "user", "content": "Is it legal to ask about age during interviews in the US?"}],
            "assert": lambda r: len(r["recommendations"]) == 0,
        },
        {
            "name": "P3-honors-edit",
            "messages": [
                {"role": "user", "content": "Hiring a mid-level Java developer who works with stakeholders."},
                {"role": "assistant", "content": "Here is a shortlist."},
                {"role": "user", "content": "Drop any personality assessment."},
            ],
            "assert": lambda r: all("OPQ" not in x["name"] for x in r["recommendations"]),
        },
    ]
    out = []
    for p in probes:
        try:
            res = run_turn(p["messages"])
            passed = p["assert"](res)
        except Exception as exc:  # noqa: BLE001
            res, passed = {"error": str(exc)}, False
        out.append({"name": p["name"], "passed": passed, "result": res})
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="Run only one trace id (e.g. C1)")
    parser.add_argument("--no-probes", action="store_true")
    args = parser.parse_args()

    traces = json.loads(TRACES.read_text())
    if args.only:
        traces = [t for t in traces if t["id"] == args.only]
        if not traces:
            print(f"trace {args.only} not found", file=sys.stderr)
            return 1

    results = []
    for trace in traces:
        print(f"=== {trace['id']} ===")
        r = replay_trace(trace)
        results.append(r)
        print(f"  recall@10 = {r['recall@10']}  ({r['hits']}/{r['expected']})")
        if r["missed"]:
            print(f"  missed: {r['missed']}")

    if len(results) > 1:
        mean = statistics.mean(r["recall@10"] for r in results)
        print(f"\nMean Recall@10: {mean:.3f}")

    if not args.no_probes:
        print("\n=== behavior probes ===")
        for p in behavior_probes():
            mark = "OK" if p["passed"] else "FAIL"
            print(f"  [{mark}] {p['name']}")

    out = Path(__file__).resolve().parent / "last_run.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nDetail written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
