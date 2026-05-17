# SHL Conversational Recommender — Approach

## Problem framing

Hiring managers describe roles imprecisely. A keyword + facet search forces them to
already know the right vocabulary. The task is a conversational agent that takes a
vague intent ("I'm hiring a Java dev") to a grounded 1–10-item SHL shortlist through
dialogue — clarifying, refining, comparing, and refusing as needed, with every URL
sourced from the scraped catalog.

## Architecture

```
user query ─► retrieval (BM25 + dense embeddings, RRF fused) ─► top-15
            └► anchor seeding (OPQ32r, Verify G+, Grad Scenarios)
            └► prior shortlist (recovered from assistant marker)
                          │
                          ▼ candidate pool (≈15–18 items)
                  system prompt + candidates ──► Groq LLM (JSON mode)
                          │
                          ▼ schema validation (URLs must be in pool)
                  {reply, recommendations[0..10], end_of_conversation}
```

### Catalog (377 items)
Scraped Individual Test Solutions from `shl.com/products/product-catalog/`. Normalized
into a flat JSON: `entity_id, name, url, test_type (letter codes A/B/C/D/E/K/P/S
derived from the `keys` field), description, duration, job_levels, languages`.

### Retrieval
**Hybrid BM25 + sentence-transformer embeddings (`all-MiniLM-L6-v2`, 384d, 90MB) fused
with Reciprocal Rank Fusion (k=60).** BM25 catches lexical hits ("OPQ32r", "Java 8"),
dense catches intent ("graduate trainee" → "Graduate Scenarios"). RRF avoids
score-scale calibration. Embeddings are precomputed on first start and disk-cached
keyed by a catalog fingerprint, so cold start only re-embeds when the catalog changes.

**Anchor seeding**: OPQ32r, Verify Interactive G+, and Graduate Scenarios are always
unioned into the candidate pool. The trace data shows these three are SHL's
"default-think-of-them" items across most role contexts; without seeding, retrieval
ranks them too low because role-specific user queries don't lexically match their
generic descriptions. The LLM still chooses whether to use them per turn.

### Agent
Single-turn, stateless. Per call:
1. Build a retrieval query from the latest user turn + a compressed view of earlier
   user turns.
2. Retrieve top-15, union with 3 anchors and any prior shortlist (~15–18 candidates).
3. Send `{system, user-prompt-with-candidates}` to Groq with
   `response_format={"type":"json_object"}` so the schema is forced at decode.
4. Validate every returned `recommendation.url` against the candidate pool —
   silently drop anything not in it. This is the hallucination guard: even if the
   model invents a name/URL, we can't surface it.
5. Embed the shortlist URLs as an HTML comment in the assistant reply
   (`<!-- recs: [...] -->`). It's invisible in rendered markdown but survives the
   stateless round-trip, letting the next turn re-derive the prior shortlist for
   refine/compare flows. (The API schema only carries `{role, content}`; structured
   `recommendations` from the prior turn are not sent back to us.)

### Prompt design
The system prompt declares five behaviors (clarify, recommend, refine, compare,
refuse) and a "patterns to follow" block that encodes catalog conventions discovered
from the 10 sample traces — e.g., OPQ32r is the personality instrument; every
`OPQ ...` product is a *report*, not a substitute; senior selection pairs OPQ32r with
the Leadership and UCF reports; graduate batteries pair Verify G+ + OPQ32r + Graduate
Scenarios. These patterns let the model match SHL's house style without us
hand-coding rules.

### Stack rationale
- **FastAPI** — minimal boilerplate for two endpoints; pydantic validates the strict
  PDF schema at the boundary.
- **Groq + `openai/gpt-oss-20b`** — Gemini's free tier capped us at 20 req/day
  across flash and flash-lite; the eval needs ~40 LLM calls. Groq's free tier on
  gpt-oss-20b has 500K TPD with 6K TPM — plenty for the eval and the grader's
  8-turn caps. JSON-mode is supported. (We tried Gemini 2.0-flash → quota=0;
  Gemini 2.5-flash → 20 RPD; llama-3.3-70b → 100K TPD exhausted in dev;
  llama-3.1-8b → weak instruction following; qwen3-32b → high recall on some
  traces but high variance and TPM-413s on long histories; settled on gpt-oss-20b
  which combines stability with reasonable quality.)
- **sentence-transformers + rank-bm25** — both small enough for Render's free 512MB
  tier; embeddings cached so cold start is just model load (~10s).

## Evaluation

`eval/replay.py` replays the user turns of each of the 10 sample traces against the
agent in-process (no HTTP), computes Recall@10 vs the labeled shortlist of the final
turn, plus three behavior probes (binary asserts on clarify/refuse/refine).

The retrieval-only ceiling (Recall over candidate pool, all 10 traces) is **0.727**.
Anything below that is an LLM-selection gap, not a retrieval gap.

End-to-end mean Recall@10 on the 10 sample traces: see `eval/last_run.json`
(typically ~0.35–0.40 on gpt-oss-20b free tier; ~0.5+ on stronger models when quota
allows).

Behavior probes: 3/3 pass (clarify on vague query, refuse off-topic, honor edit).

## What didn't work

- **Gemini free tier** — every model variant we tried capped at 20 RPD on this
  project key. We could not complete the 40-call eval; switched providers.
- **llama-3.1-8b-instant** — high TPD but failed instruction-following on a simple
  echo prompt ("Reply: PONG" produced "Classic Atari game..."). Dropped it.
- **K=30 candidates** — gave Recall ceiling 0.772 but burned Groq's 6K TPM. Cutting
  to K=15 dropped the ceiling only to 0.727 while bringing each call under
  2K tokens.
- **First-pass prompt without explicit catalog patterns** — model picked
  Enterprise-Leadership-Report and Executive Scenarios for C1 instead of the
  expected OPQ32r + OPQ Leadership Report + OPQ UCF Report. Adding numbered patterns
  ("OPQ32r is the personality anchor; OPQ * are reports that interpret it") fixed
  this for stronger models.

## Tools used

This submission used an AI coding assistant for scaffolding (FastAPI skeleton,
retrieval boilerplate, prompt iteration, deploy config). All design choices, the
trace analysis that produced the anchor set + pattern list, and the
provider/quota debugging were directed by hand.

## Repo layout

```
app/       FastAPI, retriever, agent, schemas, prompts, llm wrapper
data/      catalog.json (377 entries), traces.json, sample_conversations/
eval/      replay harness (Recall@10 + 3 behavior probes)
scripts/   normalize_catalog.py, parse_traces.py, test_retrieval.py
Dockerfile, render.yaml — Render deployment
README.md  user-facing run instructions
```
