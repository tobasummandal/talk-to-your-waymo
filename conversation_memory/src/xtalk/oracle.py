"""Perfect-reading ablation: the memory's rules on their own, without an LLM reading the question.

In the real system an LLM reads each question first (X-CPS's classify and extract_key_info calls), and
the memory fills in what the question leaves out. A miss can therefore come from either. Here the LLM
reading is replaced by a *perfect reader*, built from the gold labels, that gets right only what the
current question states by itself:

- the question type (from the gold category, and whether the gold answer is about a road user);
- a road user the question names ("agent 11", "the car marked 11") or describes for the first time
  ("the car behind us" before anyone discussed it), or describes by position again ("the one behind
  us"): found perfectly, as X-CPS's grounding would at best;
- an explicit moment ("at 7 seconds", "the 9th second"): found perfectly.

Everything that refers back ("it", "that one", "the other one", "then", "a few seconds ago", "and
agent 10?") is left to the memory, exactly as in the real system. No LLM, no X-CPS, no API calls.

    python -m xtalk.oracle                         # development sets
    python -m xtalk.oracle --runs runs/main runs/long   # + which real misses were the reading's fault

Output: follow-up accuracy with perfect reading, per benchmark, and for each memory miss in the given
runs whether perfect reading fixes it (the LLM's reading was at fault) or not (the memory's rules were).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from xcps.explain.query.key_info import KeyInfo

from xtalk import config
from xtalk.memory import ConversationMemory, Turn, resolve

DT = 0.1
_NAMED = re.compile(r"\b(?:agent|car|vehicle|truck|number|no\.?|marked|#)\s*#?(\d+)\b", re.I)
_EXPLICIT_TIME = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b(?!\s+ago)|\b(\d+)(?:st|nd|rd|th)\s+second\b", re.I)
_POSITION = re.compile(r"\b(?:behind|left|right|ahead|in front|front of|crossing|next to|beside)\b", re.I)

# X-CPS's question types (without the category prefix, as resolve.py uses them)
_TYPE = {("A", True): "AGENT_PREDICTED", ("A", False): "EGO_ATTR",
         ("B", True): "ACTION_AT_TIME", ("B", False): "ACTION_AT_TIME",
         ("C", True): "AGENT_INFLUENCE", ("C", False): "WHY_ACTION",
         ("D", True): "WHY_NOT_ACTION", ("D", False): "WHY_NOT_ACTION",
         ("E", True): "AGENT_NOT_OBSERVED", ("E", False): "CAMERA_FAILURE"}


def perfect_reading(text: str, gold: dict, earlier_agents: set[int]) -> tuple[KeyInfo, str | None]:
    """What a perfect reader takes from this question alone, and its question type."""
    agent, category = gold.get("agent"), gold.get("category")
    subcategory = _TYPE.get((category, agent is not None))
    explicit_id = None
    if agent is not None:
        named = {int(n) for n in _NAMED.findall(text)}
        if agent in named or agent not in earlier_agents or _POSITION.search(text):
            explicit_id = agent  # named, new, or described by position: reading + grounding's job
    timestamp = None
    if _EXPLICIT_TIME.search(text) and gold.get("time_s") is not None:
        timestamp = round(gold["time_s"] / DT)
    return KeyInfo(explicit_id, False, None, timestamp, None, None), subcategory


def num_frames(scene: str) -> int:
    for path in (config.ROOT / "scenes" / scene / "scene.json",
                 config.ROOT.parents[1] / "xcps-shared" / "data" / "scenes" / scene / "scene.json",
                 config.ROOT.parent / "external" / "xcps-shared" / "data" / "scenes" / scene / "scene.json"):
        if path.is_file():
            ego = json.loads(path.read_text())["ego"]
            return len(ego["x"] if isinstance(ego, dict) else ego)
    raise FileNotFoundError(f"scene.json for {scene}")


def run_conversation(conv: dict) -> list[dict]:
    """The memory alone on one conversation, with perfect reading."""
    frames = num_frames(conv["scene"])
    memory = ConversationMemory(conv["scene"], DT)
    earlier: set[int] = set()
    rows = []
    for index, step in enumerate(conv["turns"]):
        gold = step.get("gold", {})
        key, subcategory = perfect_reading(step["text"], gold, earlier)
        clock = min(round(float(step["asked_at"]) / DT), frames - 1)
        r = resolve(step["text"], key, subcategory, memory, clock, frames)
        gold_frame = None if gold.get("time_s") is None else round(gold["time_s"] / DT)
        ok = r.agent_id == gold.get("agent") and gold_frame is not None and abs(r.frame - gold_frame) <= 1
        rows.append({"conversation": conv["id"], "turn": index, "text": step["text"], "ok": ok,
                     "used_agent": r.agent_id, "used_time_s": round(r.frame * DT, 2),
                     "gold_agent": gold.get("agent"), "gold_time_s": gold.get("time_s"),
                     "resolution": r.as_dict()})
        memory.record(Turn(index, step["text"], clock, r.frame, r.agent_id, gold.get("category"),
                           subcategory, None, "ok", [], r.as_dict()),
                      SimpleNamespace(category=gold.get("category"), subcategory=subcategory))
        if gold.get("agent") is not None:
            earlier.add(gold["agent"])
    return rows


def evaluate(path: Path) -> list[dict]:
    conversations = json.loads(path.read_text())["conversations"]
    return [row for conv in conversations for row in run_conversation(conv)]


def blame(run_dir: Path, oracle: dict[tuple, dict]) -> dict:
    """Each real memory-variant miss: fixed by perfect reading (the LLM read it wrong) or not (memory)."""
    from xtalk import metrics

    out = defaultdict(lambda: {"misses": 0, "reading": [], "memory": []})
    for row in metrics.score(metrics.load_rows(run_dir / "turns.jsonl")):
        if row["variant"] not in ("memory", "memory+prompt") or row["turn"] == 0 or row["grounded_ok"]:
            continue
        o = oracle.get((row["conversation"], row["turn"]))
        if o is None:
            continue
        entry = out[(row["model"], row["variant"])]
        entry["misses"] += 1
        entry["reading" if o["ok"] else "memory"].append(f'{row["conversation"]} {row["turn"]}: "{row["text"]}"')
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conversations", nargs="+", type=Path,
                        default=[config.ROOT / "benchmarks" / "conversations.json",
                                 config.ROOT / "benchmarks" / "long_drives.json"])
    parser.add_argument("--runs", nargs="*", type=Path, default=[])
    args = parser.parse_args(argv)

    oracle = {}
    for path in args.conversations:
        rows = evaluate(path)
        follow = [r for r in rows if r["turn"] > 0]
        print(f"{path.name}: perfect reading, follow-ups right car + moment "
              f"{sum(r['ok'] for r in follow)}/{len(follow)} = {100 * sum(r['ok'] for r in follow) / len(follow):.1f}%")
        for r in follow:
            if not r["ok"]:
                print(f"  miss {r['conversation']} {r['turn']}: \"{r['text']}\" -> agent {r['used_agent']} at "
                      f"{r['used_time_s']} s (gold agent {r['gold_agent']} at {r['gold_time_s']} s)")
        oracle.update({(r["conversation"], r["turn"]): r for r in rows})
    for run in args.runs:
        print(f"\n{run}: real memory misses, by cause")
        for (model, variant), e in sorted(blame(run, oracle).items()):
            print(f"  {model} {variant}: {e['misses']} misses, {len(e['reading'])} the LLM's reading, "
                  f"{len(e['memory'])} the memory's rules")
            for line in e["reading"]:
                print(f"    reading: {line}")
            for line in e["memory"]:
                print(f"    memory:  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
