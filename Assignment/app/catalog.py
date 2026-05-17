"""Catalog loader: a single function returning the normalized list of entries."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "catalog.json"


@lru_cache(maxsize=1)
def load_catalog() -> list[dict]:
    return json.loads(CATALOG_PATH.read_text())


def catalog_by_url() -> dict[str, dict]:
    return {e["url"]: e for e in load_catalog()}
