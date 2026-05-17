"""Hybrid retrieval over the SHL catalog.

  * BM25 over a concatenated text field (name, keys, description, job levels).
  * Dense embeddings via sentence-transformers (all-MiniLM-L6-v2, 384d).
  * Fused with reciprocal rank fusion (RRF, k=60).

The dense embeddings are computed once at module load and cached to disk so cold
start is fast — only the user query is embedded per request.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.catalog import load_catalog

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIR = Path(__file__).resolve().parents[1] / "data" / "embeddings"
RRF_K = 60  # standard RRF constant; small k boosts top of each list

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _doc_text(entry: dict) -> str:
    parts = [
        entry["name"],
        " ".join(entry.get("keys") or []),
        " ".join(entry.get("job_levels") or []),
        entry.get("description") or "",
    ]
    return "\n".join(p for p in parts if p)


def _catalog_fingerprint(entries: list[dict]) -> str:
    h = hashlib.sha1()
    for e in entries:
        h.update(e["url"].encode())
        h.update(e["name"].encode())
    return h.hexdigest()[:12]


class Retriever:
    def __init__(self) -> None:
        self.entries = load_catalog()
        self.docs = [_doc_text(e) for e in self.entries]
        self.bm25 = BM25Okapi([_tokenize(d) for d in self.docs])
        self._model: SentenceTransformer | None = None
        self.embeddings = self._load_or_compute_embeddings()
        self._name_index = {e["name"].lower(): i for i, e in enumerate(self.entries)}

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(EMBED_MODEL)
        return self._model

    def _load_or_compute_embeddings(self) -> np.ndarray:
        EMBED_DIR.mkdir(parents=True, exist_ok=True)
        fp = _catalog_fingerprint(self.entries)
        cache = EMBED_DIR / f"catalog-{fp}.npy"
        if cache.exists():
            return np.load(cache)
        embeddings = self._get_model().encode(
            self.docs,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        np.save(cache, embeddings)
        return embeddings

    def _bm25_ranks(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(_tokenize(query))
        return list(np.argsort(scores)[::-1])

    def _dense_ranks(self, query: str) -> list[int]:
        q = self._get_model().encode(
            query, convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)
        scores = self.embeddings @ q
        return list(np.argsort(scores)[::-1])

    def search(self, query: str, k: int = 20) -> list[dict]:
        bm25 = self._bm25_ranks(query)
        dense = self._dense_ranks(query)
        rrf: dict[int, float] = {}
        for rank, idx in enumerate(bm25):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (RRF_K + rank)
        for rank, idx in enumerate(dense):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (RRF_K + rank)
        top = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [self.entries[idx] for idx, _ in top]

    def get_by_name(self, name: str) -> dict | None:
        idx = self._name_index.get(name.lower().strip())
        return self.entries[idx] if idx is not None else None


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
