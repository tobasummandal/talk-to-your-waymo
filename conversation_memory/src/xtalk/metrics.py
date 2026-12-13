"""Score a run's turns against the gold labels and summarize per model and variant.

Per turn (all automatic, no language model):

- `agent_ok`: X-CPS answered about the gold road user (gold "none" needs no road user);
- `time_ok`: X-CPS answered about the gold moment, within one frame (0.1 s);
- `category_ok`: X-CPS read the gold question type (A to E);
- `grounded_ok`: `agent_ok` and `time_ok` together: the answer is about the right thing;
- `answered`: X-CPS produced an answer (`status` "ok");
- `names_gold_agent`: the answer text names the gold road user ("Agent 11");
- `repetition`: the largest word overlap (Jaccard) between the answer and any earlier answer in
  the same conversation; high values mean the follow-up got the same answer again.

The headline numbers use follow-up turns only (turn 2 onwards): first turns are the same
question in every variant, so they show X-CPS itself, not what memory adds.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

_WORDS = re.compile(r"[a-z0-9.]+")


def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _jaccard(a: str, b: str) -> float:
    x, y = set(_WORDS.findall(a.lower())), set(_WORDS.findall(b.lower()))
    return len(x & y) / len(x | y) if x and y else 0.0


def score(rows: list[dict]) -> list[dict]:
    earlier: dict[tuple, list[str]] = defaultdict(list)
    scored = []
    for row in sorted(rows, key=lambda r: (r["model"], r["variant"], r["repeat"], r["conversation"], r["turn"])):
        gold_frame = None if row["gold_time_s"] is None else round(row["gold_time_s"] * 10)
        agent_ok = row["used_agent"] == row["gold_agent"]
        time_ok = row["used_frame"] is not None and gold_frame is not None and abs(row["used_frame"] - gold_frame) <= 1
        answer = row.get("answer") or ""
        key = (row["model"], row["variant"], row["repeat"], row["conversation"])
        repetition = max((_jaccard(answer, prev) for prev in earlier[key]), default=0.0)
        earlier[key].append(answer)
        gold = row["gold_agent"]
        scored.append({
            **row,
            "agent_ok": agent_ok,
            "time_ok": time_ok,
            "category_ok": row["used_category"] == row["gold_category"],
            "grounded_ok": agent_ok and time_ok,
            "answered": row["status"] == "ok",
            "names_gold_agent": gold is None or bool(re.search(rf"\bagent\s*{gold}\b", answer, re.I)),
            "repetition": round(repetition, 3),
        })
    return scored


METRICS = ("grounded_ok", "agent_ok", "time_ok", "category_ok", "answered", "names_gold_agent")


def summarize(scored: list[dict], follow_ups_only: bool = True) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in scored:
        if follow_ups_only and row["turn"] == 0:
            continue
        groups[(row["model"], row["variant"])].append(row)
    table = []
    for (model, variant), rows in sorted(groups.items()):
        n = len(rows)
        entry = {"model": model, "variant": variant, "turns": n}
        for metric in METRICS:
            entry[metric] = round(100 * sum(r[metric] for r in rows) / n, 1)
        entry["repetition"] = round(sum(r["repetition"] for r in rows) / n, 3)
        entry["latency_s"] = round(sum(r["latency_s"] for r in rows) / n, 2)
        entry["prompt_tokens"] = round(sum(r["prompt_tokens"] for r in rows) / n)
        entry["cost_usd"] = round(sum(r["cost_usd"] for r in rows), 4)
        if any("judge" in r for r in rows):
            judged = [r["judge"] for r in rows if isinstance(r.get("judge"), dict)]
            if judged:
                entry["judge_on_target"] = round(100 * sum(j.get("on_target", False) for j in judged) / len(judged), 1)
                entry["judge_contradiction"] = round(100 * sum(j.get("contradicts_earlier", False) for j in judged) / len(judged), 1)
                entry["judge_helpful"] = round(sum(j.get("helpfulness", 0) for j in judged) / len(judged), 2)
        table.append(entry)
    return table


def markdown(table: list[dict]) -> str:
    if not table:
        return "(no rows)\n"
    columns = list(table[0].keys())
    for row in table[1:]:
        columns += [c for c in row if c not in columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in table:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def failures(scored: list[dict], variant: str = "memory") -> list[str]:
    """One line per follow-up turn of `variant` that answered about the wrong thing."""
    out = []
    for r in scored:
        if r["variant"] != variant or r["turn"] == 0 or r["grounded_ok"]:
            continue
        out.append(
            f"- [{r['model']}] {r['conversation']} turn {r['turn']}: \"{r['text']}\" -> agent "
            f"{r['used_agent']} at frame {r['used_frame']} (gold: agent {r['gold_agent']} at "
            f"{r['gold_time_s']} s; resolution: {r.get('resolution')})"
        )
    return out
