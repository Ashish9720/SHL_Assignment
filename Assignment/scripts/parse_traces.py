"""Parse the 10 sample conversation markdown traces into structured JSON.

Each trace becomes:
    {
        "id": "C1",
        "turns": [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "...", "recommendations": [...], "end_of_conversation": false}
        ],
        "expected_shortlist": [{"name": "...", "url": "...", "test_type": "..."}],
        "user_facts": "...",   # everything the user said, concatenated
    }
"""
from __future__ import annotations

import json
import re
from pathlib import Path

TRACES_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_conversations" / "GenAI_SampleConversations"
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "traces.json"

TURN_RE = re.compile(r"^### Turn \d+\s*$", re.MULTILINE)
USER_BLOCK_RE = re.compile(r"\*\*User\*\*\s*\n\n>\s*(.+?)(?=\n\n)", re.DOTALL)
AGENT_HEADER_RE = re.compile(r"\*\*Agent\*\*\s*\n")
END_RE = re.compile(r"`end_of_conversation`:\s*\*\*(true|false)\*\*", re.IGNORECASE)
NO_RECS_RE = re.compile(r"No recommendations this turn", re.IGNORECASE)
TABLE_ROW_RE = re.compile(
    r"^\|\s*\d+\s*\|\s*(?P<name>[^|]+?)\s*\|\s*(?P<test_type>[^|]+?)\s*\|"
    r"\s*(?P<keys>[^|]+?)\s*\|\s*(?P<duration>[^|]+?)\s*\|\s*(?P<languages>[^|]+?)\s*\|"
    r"\s*<(?P<url>https?://[^>]+)>\s*\|\s*$",
    re.MULTILINE,
)


def parse_turn(turn_text: str) -> dict:
    user_match = USER_BLOCK_RE.search(turn_text)
    user_content = user_match.group(1).strip() if user_match else ""

    agent_split = AGENT_HEADER_RE.split(turn_text, maxsplit=1)
    agent_text = agent_split[1] if len(agent_split) > 1 else ""

    recs = []
    if not NO_RECS_RE.search(agent_text):
        for m in TABLE_ROW_RE.finditer(agent_text):
            recs.append({
                "name": m.group("name").strip(),
                "test_type": m.group("test_type").strip(),
                "url": m.group("url").strip(),
            })

    end_match = END_RE.search(agent_text)
    end_of_conversation = end_match.group(1).lower() == "true" if end_match else False

    # Strip metadata lines from agent reply text for cleaner storage
    reply = AGENT_HEADER_RE.split(turn_text, maxsplit=1)[-1]
    reply = re.sub(r"\|.*\|\s*$", "", reply, flags=re.MULTILINE)  # tables
    reply = re.sub(r"_`?end_of_conversation`?.*?_", "", reply, flags=re.DOTALL)
    reply = re.sub(r"_No recommendations.*?_", "", reply, flags=re.DOTALL)
    reply = re.sub(r"^\|.*$", "", reply, flags=re.MULTILINE)
    reply = "\n".join(line for line in reply.splitlines() if line.strip()).strip()

    return {
        "user": user_content,
        "assistant": reply,
        "recommendations": recs,
        "end_of_conversation": end_of_conversation,
    }


def parse_trace(path: Path) -> dict:
    text = path.read_text()
    chunks = TURN_RE.split(text)
    turns = [parse_turn(chunk) for chunk in chunks[1:]]

    user_facts = "\n".join(t["user"] for t in turns if t["user"])

    # The expected shortlist is the recommendations from the last turn that has any
    expected = []
    for t in reversed(turns):
        if t["recommendations"]:
            expected = t["recommendations"]
            break

    return {
        "id": path.stem,
        "turns": turns,
        "user_facts": user_facts,
        "expected_shortlist": expected,
    }


def main() -> None:
    traces = []
    for path in sorted(TRACES_DIR.glob("C*.md"), key=lambda p: int(p.stem[1:])):
        traces.append(parse_trace(path))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(traces, indent=2, ensure_ascii=False))
    print(f"Wrote {len(traces)} traces to {OUT_PATH}")
    for t in traces:
        print(f"  {t['id']}: {len(t['turns'])} turns, "
              f"{len(t['expected_shortlist'])} expected recs")


if __name__ == "__main__":
    main()
