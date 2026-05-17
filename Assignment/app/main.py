"""FastAPI app: /health and /chat. Stateless — every /chat carries full history."""
from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from app.agent import run_turn
from app.schemas import ChatRequest, ChatResponse

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
log = logging.getLogger("shl-recommender")

app = FastAPI(
    title="SHL Conversational Recommender",
    description="POST /chat with a stateless conversation history; GET /health for readiness.",
    version="1.0.0",
)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        messages = [m.model_dump() for m in req.messages]
        result = run_turn(messages)
    except Exception as exc:
        log.exception("chat turn failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ChatResponse(**result)
