"""Normalize the scraped SHL catalog into a clean, consumable JSON file.

Operations:
  - Load source with strict=False (handles embedded control chars).
  - Collapse internal whitespace in names.
  - Derive `test_type` letter codes from the `keys` array (e.g. "C, K").
  - Drop entries missing the load-bearing fields (name, link).
  - Dedupe by canonical URL.
  - Fix the known "Simations" typo if present.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SRC = Path.home() / "Downloads" / "shl_product_catalog.json"
DST = Path(__file__).resolve().parents[1] / "data" / "catalog.json"

# Key-name (as used by SHL) → single-letter test_type code (as required by the PDF schema).
KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}
KEY_TYPO_FIXES = {"Simations": "Simulations"}


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip()


def derive_test_type(keys: list[str]) -> str:
    codes: list[str] = []
    for k in keys:
        k = KEY_TYPO_FIXES.get(k, k)
        if code := KEY_TO_CODE.get(k):
            if code not in codes:
                codes.append(code)
    return ", ".join(codes)


def normalize_entry(raw: dict) -> dict | None:
    name = normalize_name(raw.get("name", ""))
    url = (raw.get("link") or "").strip()
    if not name or not url:
        return None
    keys = [KEY_TYPO_FIXES.get(k, k) for k in raw.get("keys") or []]
    return {
        "entity_id": raw.get("entity_id"),
        "name": name,
        "url": url,
        "test_type": derive_test_type(keys),
        "keys": keys,
        "description": (raw.get("description") or "").strip(),
        "duration": (raw.get("duration") or "").strip(),
        "job_levels": raw.get("job_levels") or [],
        "languages": raw.get("languages") or [],
        "remote": raw.get("remote") or "",
        "adaptive": raw.get("adaptive") or "",
    }


def main() -> int:
    if not SRC.exists():
        print(f"source not found: {SRC}", file=sys.stderr)
        return 1
    raw = SRC.read_text()
    data = json.loads(raw, strict=False)

    normalized = []
    seen_urls: set[str] = set()
    skipped = 0
    for r in data:
        n = normalize_entry(r)
        if n is None:
            skipped += 1
            continue
        if n["url"] in seen_urls:
            continue
        seen_urls.add(n["url"])
        normalized.append(n)

    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(json.dumps(normalized, indent=2, ensure_ascii=False))

    type_counts: dict[str, int] = {}
    for n in normalized:
        for code in (n["test_type"] or "?").split(", "):
            type_counts[code] = type_counts.get(code, 0) + 1

    print(f"wrote {len(normalized)} entries to {DST}")
    print(f"  skipped (missing name/link): {skipped}")
    print(f"  test_type distribution: {dict(sorted(type_counts.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
