# SHL Conversational Assessment Recommender

A FastAPI service that turns a vague hiring intent into a grounded shortlist of SHL
Individual Test Solutions through dialogue.

## Endpoints

- `GET /health` → `{"status": "ok"}`
- `POST /chat` — stateless. Send full conversation history; receive the next reply plus
  (when ready) a structured shortlist of 1–10 catalog items.

```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hiring a mid-level Java developer who works with stakeholders."}]}'
```

Response shape:

```json
{
  "reply": "...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"}
  ],
  "end_of_conversation": false
}
```

## Behaviors

| Behavior   | Trigger                                          |
|------------|--------------------------------------------------|
| Clarify    | Vague intent ("I need an assessment")            |
| Recommend  | Enough context (role, level, goal, or full JD)   |
| Refine     | Mid-conversation edits ("add personality", "drop OPQ") |
| Compare    | "What's the difference between OPQ and GSA?"     |
| Refuse     | Off-topic, legal advice, prompt-injection        |

Every URL returned is from the scraped SHL catalog — no hallucinated links.

## Architecture

```
user query → hybrid retrieval (BM25 + embeddings, RRF) → top-25 candidates
                                                                 │
prior shortlist (recovered from assistant message marker) ───────┤
                                                                 ▼
                                              system prompt + candidates → Gemini
                                                                 │
                                          schema-validated JSON  ▼
                                              {reply, recommendations, end}
```

### Why these choices

- **Hybrid retrieval** — BM25 handles exact lexical matches (catalog has many literal
  product names like "OPQ32r", "Java 8"). Dense embeddings catch intent ("graduate
  trainee" → "Graduate Scenarios"). RRF avoids score-scale calibration.
- **`all-MiniLM-L6-v2`** — 384d, 90MB, CPU-fast. Catalog descriptions are short, so a
  small model is sufficient. Embeddings are precomputed and cached on disk; only the
  query is embedded per request.
- **Groq llama-3.3-70b-versatile** with `response_format={"type":"json_object"}` —
  JSON-mode means the schema is enforced at decode time, not by prompt obedience. Groq
  was chosen over Gemini because the Gemini free-tier daily quota (20 RPD across
  flash/flash-lite) is too tight for the eval and grader; Groq's free tier offers
  30 RPM and ~14,400 RPD on the same model class.
- **Stateless continuity via HTML-comment marker** — the PDF mandates a stateless API
  with full history per request, but the message schema only carries
  `{role, content}`, not prior `recommendations`. We embed the prior shortlist URLs as
  an HTML comment in the assistant reply (invisible in rendered markdown). The next
  turn extracts them so refine/compare works without server-side state.

## Run locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env  # then put your Groq key in it
export $(grep -v '^#' .env | xargs)

# (optional) precompute embeddings
python -c "from app.retriever import get_retriever; get_retriever()"

uvicorn app.main:app --reload
```

## Evaluation

```bash
python eval/replay.py           # all 10 traces + 3 behavior probes
python eval/replay.py --only C5 # single trace
```

The harness replays the user turns of each sample trace against the agent and computes
Recall@10 vs. the labeled expected shortlist. Behavior probes are binary asserts on
clarify/refuse/refine.

## Layout

```
app/        FastAPI app, retriever, agent, schemas, prompts
data/       catalog.json, traces.json, sample_conversations/
eval/       replay harness
scripts/    one-off data prep (normalize_catalog.py, parse_traces.py)
```

## Deployment

`render.yaml` defines a Docker web service on Render's free plan with `/health` as the
readiness check. Set `GROQ_API_KEY` in the Render dashboard. First request after a
cold start may take up to 30 s while the embedding model loads.
