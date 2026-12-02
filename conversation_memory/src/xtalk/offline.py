"""A stand-in language model for dry runs and tests: no key, no network, no cost.

It answers X-CPS's two query prompts with fixed rules (keyword classification, and X-CPS's own
rule reader `parse_key_info` for the key information) and every explanation prompt with a
short placeholder that names the road users the prompt mentions. A dry run therefore exercises
the whole pipeline, the X-CPS models and attribution included, and its grounding and timing
numbers are real; only the answer texts are fake.
"""

from __future__ import annotations

import json
import re

from xcps.explain.query.key_info import parse_key_info

_QUERY = re.compile(r"User query:\s*(.*?)\s*\nOutput:\s*$", re.S)

# (pattern, (category, subcategory)), first match wins.
_RULES = [
    (r"camera (?:failed|fails|broke|is blocked)|camera failure", ("E", "CAMERA_FAILURE")),
    (r"not (?:been )?(?:observed|seen|detected)", ("E", "AGENT_NOT_OBSERVED")),
    (r"(?:what if|what would|would the|if the).*(?:light|signal).*red", ("E", "TRAFFIC_LIGHT")),
    (r"(?:what if|what would|would).*(?:accelerat|decelerat|lane)", ("E", "AGENT_ACTION")),
    (r"why (?:didn't|doesn't|did not|does not|not)|why .* not ", ("D", "WHY_NOT_ACTION")),
    (r"influenc|affect|role of|impact", ("C", "AGENT_INFLUENCE")),
    (r"\bwhy\b|how come|what caused", ("C", "WHY_ACTION")),
    (r"doing|action|perform|behav", ("B", "ACTION_AT_TIME")),
    (r"probabilit|confiden", ("A", "TRAFFIC_LIGHT_CONFIDENCE")),
    (r"colou?r|light", ("A", "TRAFFIC_LIGHT_STATUS")),
    (r"predict", ("A", "AGENT_PREDICTED")),
]
_AGENT_WORDS = re.compile(r"\b(?:agent|vehicle|car|truck)\s+\d+|\b(?:it|its|that|other)\b", re.I)


def classify_text(text: str) -> tuple[str, str]:
    lowered = text.lower()
    for pattern, label in _RULES:
        if re.search(pattern, lowered):
            return label
    if re.search(r"velocity|speed|heading|position", lowered):
        if _AGENT_WORDS.search(text) and not re.search(r"\bego\b", lowered):
            return "A", "AGENT_OBSERVED"
        return "A", "EGO_ATTR"
    return "C", "WHY_ACTION"


def key_info_json(text: str) -> str:
    info = parse_key_info(text)
    return json.dumps(
        {
            "agent": {
                "explicit_id": info.agent_explicit_id,
                "is_fuzzy": info.agent_is_fuzzy,
                "intent_location": info.intent_location,
                "reference": info.reference,
            },
            "timestamp": "current" if info.timestamp is None else info.timestamp,
            "camera": info.camera,
        }
    )


class OfflineLLM:
    """X-CPS's client interface, answered by rules. `calls` counts the prompts it saw."""

    def __init__(self):
        self.calls: list[str] = []

    def complete(self, messages, *, model, temperature, max_tokens) -> str:
        content = messages[-1]["content"]
        match = _QUERY.search(content)
        if match and "classify the query" in content:
            self.calls.append("classification")
            category, subcategory = classify_text(match.group(1))
            return f"({category}, {subcategory})"
        if match and "key information extractor" in content:
            self.calls.append("key_information")
            return key_info_json(match.group(1))
        self.calls.append("explanation")
        agents = sorted(set(re.findall(r"[Aa]gent[ _]?(\d+)", content)), key=int)[:3]
        named = ", ".join(f"Agent {a}" for a in agents) or "no other road user"
        return f"[offline answer] The planner's decision is explained from evidence about {named}."

    # The same bookkeeping hooks as TalkLLM, so the runner treats both alike.
    def mark(self) -> int:
        return len(self.calls)

    def since(self, mark: int) -> dict:
        return {"llm_calls": len(self.calls) - mark, "cache_hits": 0, "prompt_tokens": 0,
                "completion_tokens": 0, "reasoning_tokens": 0, "cost_usd": 0.0,
                "llm_latency_s": 0.0}
