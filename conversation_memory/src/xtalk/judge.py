"""An LLM grader for what string matching cannot see: is the answer about what the passenger
meant, does it contradict an earlier answer, and is it useful.

The grader is told the gold meaning of the question, so it grades the answer against what the
passenger meant, not against what the system thought they meant. It sees the conversation as
that variant actually played it. It never grades its own answers when the configured
`judge_model` differs from the answering model.
"""

from __future__ import annotations

import json
import re

JUDGE_INSTRUCTIONS = """You grade one answer from an autonomous-vehicle explanation system in a \
multi-turn conversation with a passenger.

You are given the conversation so far, the passenger's latest question, what that question \
actually refers to (ground truth), and the system's answer. Grade only the answer.

Return a JSON object with exactly these keys:
- "on_target": true if the answer is about the road user and moment the question refers to \
(ground truth), false otherwise.
- "contradicts_earlier": true if the answer states a fact that conflicts with an earlier \
system answer in the conversation, false otherwise.
- "helpfulness": an integer from 1 (useless to the passenger) to 5 (directly and clearly \
answers what they meant).
- "reason": one short sentence."""


def _meaning(row: dict) -> str:
    who = "the ego vehicle itself" if row["gold_agent"] is None else f"Agent {row['gold_agent']}"
    return f"{who}, at {row['gold_time_s']} s into the drive (question type {row['gold_category']})"


def judge_messages(history: list[dict], row: dict) -> list[dict]:
    lines = []
    for turn in history:
        lines.append(f"Passenger (at {turn['asked_at_s']} s): {turn['text']}")
        lines.append(f"System: {turn.get('answer') or '(no answer)'}")
    conversation = "\n".join(lines) or "(this is the first question)"
    user = (
        f"Conversation so far:\n{conversation}\n\n"
        f"Latest question (asked at {row['asked_at_s']} s): {row['text']}\n"
        f"What it refers to (ground truth): {_meaning(row)}\n\n"
        f"System's answer:\n{row.get('answer') or '(no answer)'}\n\nJSON:"
    )
    return [{"role": "system", "content": JUDGE_INSTRUCTIONS}, {"role": "user", "content": user}]


def parse_verdict(reply: str) -> dict:
    match = re.search(r"\{.*\}", reply, re.S)
    if not match:
        return {"error": f"unreadable verdict: {reply[:200]}"}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"error": f"unreadable verdict: {reply[:200]}"}
    return {
        "on_target": bool(data.get("on_target")),
        "contradicts_earlier": bool(data.get("contradicts_earlier")),
        "helpfulness": int(data.get("helpfulness", 0) or 0),
        "reason": str(data.get("reason", ""))[:300],
    }


def judge_rows(rows: list[dict], llm) -> list[dict]:
    """Add a `judge` verdict to every row that has an answer; rows keep their order."""
    by_conversation: dict[tuple, list[dict]] = {}
    for row in sorted(rows, key=lambda r: (r["model"], r["variant"], r["repeat"], r["conversation"], r["turn"])):
        key = (row["model"], row["variant"], row["repeat"], row["conversation"])
        history = by_conversation.setdefault(key, [])
        if row.get("answer"):
            reply = llm.complete(judge_messages(history, row), model="judge", temperature=0.0, max_tokens=300)
            row["judge"] = parse_verdict(reply)
        history.append(row)
    return rows
