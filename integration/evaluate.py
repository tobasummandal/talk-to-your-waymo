"""The fourth variant: the whole system, scored with the same benchmark, report and judge.

`xtalk run` compares three ways of carrying a conversation (`none`, `transcript`, `memory`), all with
X-CPS's own answer prompt. This adds `memory+prompt`: memory, the emotion-adapted style and our own
last stage (integration/answer.py), through `Session`. Its rows go into the same run folder, so
`xtalk report` and `xtalk judge` put it next to the other three.

    cd conversation_memory                                           # in the project environment
    xtalk run --name main                                            # none, transcript, memory
    (cd .. && python -m integration.evaluate --name main)            # memory+prompt
    xtalk report runs/main && xtalk judge runs/main

`--no-emotion` keeps one neutral style, to separate the prompt's effect from the style's.
"""

from __future__ import annotations

import argparse
import json
import sys

from integration.session import Session

VARIANT = "memory+prompt"


def rows_for(conv: dict, session: Session, model_key: str, repeat: int, variant: str) -> list[dict]:
    rows = []
    for index, step in enumerate(conv["turns"]):
        misses = getattr(session.models, "misses", 0)
        reply = session.ask(step["text"], float(step["asked_at"]))
        about, gold = reply["about"], step.get("gold", {})
        frame = None if about["seconds"] is None else session.ctx.frame(about["seconds"])
        rows.append({
            "conversation": conv["id"], "scene": conv["scene"], "turn": index,
            "variant": variant, "model": model_key, "repeat": repeat,
            "text": step["text"], "asked_at_s": float(step["asked_at"]),
            "gold_agent": gold.get("agent"), "gold_time_s": gold.get("time_s"),
            "gold_category": gold.get("category"),
            "used_agent": about["agent"], "used_frame": frame,
            "used_category": about["category"], "used_subcategory": about["subcategory"],
            "status": reply["status"], "error": None,
            "answer": reply["answer"], "update": reply["update"],
            "cited_agents": session.memory.turns[-1].cited_agents,
            "resolution": reply["resolution"], "context": None,
            "emotion": reply["emotion"],
            "latency_s": reply["latency_s"],
            "attribution_computed": getattr(session.models, "misses", 0) - misses,
            **{k: reply[k] for k in ("llm_calls", "cache_hits", "prompt_tokens", "completion_tokens",
                                     "reasoning_tokens", "cost_usd", "llm_latency_s") if k in reply},
        })
    return rows


def main(argv=None) -> int:
    from xtalk import config, metrics
    from xtalk.cli import _llm, _models
    from xtalk.llm import BudgetExceeded
    from xtalk.runner import write_rows

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="main")
    parser.add_argument("--models", default="gpt-4o,sol")
    parser.add_argument("--conversations", default=str(config.ROOT / "benchmarks" / "conversations.json"))
    parser.add_argument("--only", help="comma-separated conversation ids")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-emotion", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args(argv)
    variant = VARIANT + ("-neutral" if args.no_emotion else "")

    with open(args.conversations, encoding="utf-8") as file:
        conversations = json.load(file)["conversations"]
    if args.only:
        conversations = [c for c in conversations if c["id"] in set(args.only.split(","))]
    results = config.RUNS / args.name / "turns.jsonl"
    done = set()
    if results.is_file():
        done = {(r["model"], r["variant"], r["repeat"], r["conversation"])
                for r in metrics.load_rows(results)}
    models = _models(args)
    try:
        for model_key in (["offline"] if args.offline else args.models.split(",")):
            for repeat in range(args.repeats):
                llm = _llm(model_key, args.offline, repeat)
                for conv in conversations:
                    if (model_key, variant, repeat, conv["id"]) in done:
                        continue
                    session = Session(conv["scene"], llm=llm, models=models,
                                      emotion=not args.no_emotion)
                    rows = rows_for(conv, session, model_key, repeat, variant)
                    write_rows(rows, results)
                    print(f"{model_key} r{repeat} {variant} {conv['id']:<18} "
                          f"{sum(r['status'] == 'ok' for r in rows)}/{len(rows)} ok  "
                          f"${sum(r.get('cost_usd', 0) for r in rows):.3f}", flush=True)
    except BudgetExceeded as err:
        print(f"stopped: {err}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
