"""The conversational agent: turn a stateless message history into the next reply.

Strategy per turn:
  1. Build a retrieval query from the conversation (latest user message plus a
     compressed view of earlier user turns).
  2. Pull top-K candidates from the hybrid retriever.
  3. Union the current shortlist (carried in the prior assistant message, if any) so
     the model can refine without us re-deriving constraints.
  4. Ask the LLM (via app.llm) for a single JSON object matching ChatResponse,
     grounded in the candidate list.
  5. Validate: every recommendation URL must be in the candidate set or current
     shortlist. Drop unknown items rather than hallucinate.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.catalog import catalog_by_url
from app.llm import chat_json
from app.prompts import SYSTEM, build_user_prompt
from app.retriever import get_retriever

log = logging.getLogger(__name__)

CANDIDATE_K = 15  # trimmed for Groq TPM headroom; coverage still validated against eval
MAX_RECOMMENDATIONS = 10

# Anchor assessments — broad-applicability items that the trace data shows the agent
# is expected to consider as defaults for senior/mid-level/graduate roles even when the
# user query doesn't explicitly ask for them. Always included in the candidate pool so
# the LLM can pick them when context warrants; the system prompt is what decides.
ANCHOR_URLS = [
    "https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/",
    "https://www.shl.com/products/product-catalog/view/shl-verify-interactive-g/",
    "https://www.shl.com/products/product-catalog/view/graduate-scenarios/",
]

_RECS_MARKER_RE = re.compile(r"<!--\s*recs:\s*(\[.*?\])\s*-->", re.DOTALL)


def _build_query(messages: list[dict]) -> str:
    user_turns = [m["content"] for m in messages if m["role"] == "user"]
    if not user_turns:
        return ""
    if len(user_turns) == 1:
        return user_turns[0]
    return user_turns[-1] + "\n\nEarlier context: " + " | ".join(user_turns[:-1])


def _extract_prior_shortlist(messages: list[dict]) -> list[dict]:
    """Recover the most recent shortlist from earlier assistant turns.

    We stash an HTML-comment marker in each assistant reply (invisible in rendered
    markdown) so a stateless replay can recover the prior shortlist without us
    tracking session state.
    """
    by_url = catalog_by_url()
    for m in reversed(messages):
        if m["role"] != "assistant":
            continue
        match = _RECS_MARKER_RE.search(m["content"])
        if not match:
            continue
        try:
            urls = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        return [by_url[u] for u in urls if u in by_url]
    return []


def _strip_recs_block(text: str) -> str:
    return _RECS_MARKER_RE.sub("", text).strip()


def _parse_model_json(raw: str) -> dict:
    """Tolerant JSON parse: strip code fences if present, then json.loads."""
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


def _validate_recs(raw_recs: list[dict], allowed: list[dict]) -> list[dict]:
    by_url = {e["url"]: e for e in allowed}
    by_name = {e["name"].lower(): e for e in allowed}
    cleaned: list[dict] = []
    seen: set[str] = set()
    for r in raw_recs or []:
        if not isinstance(r, dict):
            continue
        url = (r.get("url") or "").strip()
        name = (r.get("name") or "").strip()
        entry = by_url.get(url) or by_name.get(name.lower())
        if entry is None or entry["url"] in seen:
            continue
        cleaned.append({
            "name": entry["name"],
            "url": entry["url"],
            "test_type": entry["test_type"],
        })
        seen.add(entry["url"])
        if len(cleaned) == MAX_RECOMMENDATIONS:
            break
    return cleaned


def run_turn(messages: list[dict]) -> dict:
    clean_messages = [
        {"role": m["role"], "content": _strip_recs_block(m["content"])}
        for m in messages
    ]
    query = _build_query(clean_messages)
    retriever = get_retriever()
    candidates = retriever.search(query, k=CANDIDATE_K) if query else []
    seen = {c["url"] for c in candidates}

    by_url = catalog_by_url()
    for anchor_url in ANCHOR_URLS:
        if anchor_url in by_url and anchor_url not in seen:
            candidates.append(by_url[anchor_url])
            seen.add(anchor_url)

    prior = _extract_prior_shortlist(messages)
    for p in prior:
        if p["url"] not in seen:
            candidates.append(p)
            seen.add(p["url"])

    user_prompt = build_user_prompt(clean_messages, candidates, prior)
    raw = chat_json(SYSTEM, user_prompt)
    parsed: dict[str, Any] = _parse_model_json(raw)

    recs = _validate_recs(parsed.get("recommendations") or [], candidates)
    reply = (parsed.get("reply") or "").strip()
    end = bool(parsed.get("end_of_conversation"))

    # Embed the shortlist URLs back into the reply so the next turn can recover them
    # (stateless API constraint from PDF). HTML comment renders to nothing in markdown.
    if recs:
        marker = f"<!-- recs: {json.dumps([r['url'] for r in recs])} -->"
        reply = f"{reply}\n\n{marker}"

    return {
        "reply": reply,
        "recommendations": recs,
        "end_of_conversation": end,
    }
