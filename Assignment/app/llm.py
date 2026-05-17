"""Thin LLM wrapper. Currently Groq (free tier, generous quota), but the surface area
is small enough that swapping providers later is one file.

Exports a single function:
    chat_json(system: str, user: str, *, temperature: float = 0.2) -> str

It calls Groq's chat completions with response_format=json_object to force valid JSON,
and retries on 429 with exponential backoff respecting any Retry-After hint.
"""
from __future__ import annotations

import logging
import os
import time

from groq import Groq, APIConnectionError, APIStatusError, RateLimitError

log = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_ATTEMPTS = 4
# Cap retry-after to keep us under the PDF's 30s per-call budget. Groq sometimes
# returns multi-minute Retry-After hints (TPM bucket reset estimate) — those are
# pessimistic; the bucket usually refills much sooner.
MAX_RETRY_SLEEP_S = 25.0


def _client() -> Groq:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    return Groq(api_key=key)


def _retry_after_seconds(exc: APIStatusError, attempt: int) -> float:
    """Pull the Retry-After header if present; otherwise exponential 2/4/8 backoff.

    Capped at MAX_RETRY_SLEEP_S — Groq's TPM-bucket retry-after is an upper bound and
    the bucket usually refills sooner than they predict.
    """
    delay = 2.0 * (2 ** attempt)
    try:
        ra = exc.response.headers.get("retry-after")
        if ra:
            delay = float(ra)
    except Exception:  # noqa: BLE001
        pass
    return min(delay, MAX_RETRY_SLEEP_S)


def chat_json(system: str, user: str, *, temperature: float = 0.2) -> str:
    """Return the raw JSON string the model produced."""
    client = _client()
    last_err: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = client.chat.completions.create(
                model=DEFAULT_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            return resp.choices[0].message.content or ""
        except RateLimitError as exc:
            last_err = exc
            delay = _retry_after_seconds(exc, attempt)
            log.warning("Groq 429 — sleeping %.1fs (attempt %d/%d)",
                        delay, attempt + 1, MAX_ATTEMPTS)
            time.sleep(delay)
        except APIConnectionError as exc:
            # Transient network blip — retry with exponential backoff.
            last_err = exc
            delay = min(2.0 * (2 ** attempt), MAX_RETRY_SLEEP_S)
            log.warning("Groq connection error — sleeping %.1fs (attempt %d/%d)",
                        delay, attempt + 1, MAX_ATTEMPTS)
            time.sleep(delay)
        except APIStatusError as exc:
            # Surface 4xx/5xx other than 429 immediately — retrying won't help.
            raise
    raise last_err  # type: ignore[misc]
