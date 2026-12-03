"""Checks a held-out file before review: layout, times, and that every gold road user is really
nearby at its moment (from scene_facts/). Plain Python, no models.

    python benchmarks/held_out_kit/check.py benchmarks/held_out.json

Prints each turn with its gold label and the facts at that moment, so a reviewer can confirm or fix
the label by eye. Problems are marked "!!".
"""

import json
import re
import sys
from pathlib import Path

FACTS = Path(__file__).resolve().parent / "scene_facts"
LINE = re.compile(r"-\s+([\d.]+) s \| (.*)")


def facts(scene: str) -> dict[float, str]:
    out = {}
    for line in (FACTS / f"{scene}.md").read_text().splitlines():
        m = LINE.match(line)
        if m:
            out[float(m.group(1))] = m.group(2)
    return out


def nearest(table: dict[float, str], t: float) -> tuple[float, str]:
    key = min(table, key=lambda k: abs(k - t))
    return key, table[key]


def main(path: str) -> int:
    convs = json.loads(Path(path).read_text())["conversations"]
    problems, turns = 0, 0
    for conv in convs:
        scene = conv["scene"]
        try:
            table = facts(scene)
        except FileNotFoundError:
            print(f"!! {conv['id']}: no fact sheet for scene {scene!r}")
            problems += 1
            continue
        end = max(table)
        print(f"\n== {conv['id']} ({scene}, {conv.get('mood', '?')})")
        last = -1.0
        for i, turn in enumerate(conv["turns"]):
            turns += 1
            gold, asked = turn.get("gold", {}), turn.get("asked_at")
            agent, t, cat = gold.get("agent"), gold.get("time_s"), gold.get("category")
            issues = []
            if not isinstance(asked, (int, float)) or asked <= last or asked > end + 1:
                issues.append(f"asked_at {asked} must increase and stay within {end:g} s")
            if cat not in list("ABCDE"):
                issues.append(f"category {cat!r}")
            if not isinstance(t, (int, float)):
                issues.append("time_s missing")
            at, fact = nearest(table, t if isinstance(t, (int, float)) else asked or 0)
            if agent is not None and not re.search(rf"\bagent {agent}:", fact):
                seen = [k for k, v in table.items() if re.search(rf"\bagent {agent}:", v)]
                issues.append(f"agent {agent} is not in the facts at {at:g} s" + (
                    f" (listed {min(seen):g}-{max(seen):g} s)" if seen else " (never listed)"))
            if isinstance(t, (int, float)) and isinstance(asked, (int, float)) and t > asked + 0.5 \
                    and cat not in ("A", "E"):
                issues.append("about a moment after it was asked (only predictions and what-ifs look ahead)")
            last = asked if isinstance(asked, (int, float)) else last
            print(f"  {i}. @{asked} s  \"{turn.get('text')}\"")
            print(f"     gold: agent {agent}, {t} s, {cat}   ({turn.get('why', '')})")
            print(f"     facts at {at:g} s: {fact}")
            for issue in issues:
                print(f"     !! {issue}")
            problems += len(issues)
    print(f"\n{len(convs)} conversations, {turns} turns, {problems} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
