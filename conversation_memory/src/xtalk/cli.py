"""`xtalk`: run the conversation benchmark, report it, grade it, check spend, or chat live.

    xtalk run --models gpt-4o,sol --variants none,transcript,memory --name main
    xtalk run --offline --fast --name dry            # no key, no cost: checks the whole pipeline
    xtalk report runs/main
    xtalk judge runs/main                            # optional LLM grading (costs a little)
    xtalk spend
    xtalk models                                     # model ids the key can use
    xtalk chat --scene red_light --model sol         # talk to it; "@7.5 question" sets the clock
    xtalk nuplan scan ~/nuplan/dataset/nuplan-v1.1/splits/mini
    xtalk nuplan convert <log.db> --start 242 --duration 120 --name nu_01 --run-models
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from xtalk import XCPS_COMMIT, config


def _check_xcps_commit() -> None:
    import subprocess

    from xcps import paths as xpaths

    try:
        head = subprocess.run(
            ["git", "-C", str(xpaths.share_root()), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return
    if head != XCPS_COMMIT:
        print(f"warning: X-CPS is at {head[:8]}, this project is pinned to {XCPS_COMMIT[:8]}",
              file=sys.stderr)


def _models(args):
    from xtalk.evidence_cache import CachedModels

    cfg = None
    if args.fast:
        from xcps.explain.attribution.planner_shap import AttributionConfig

        cfg = AttributionConfig(seed=0, nsamples=64, background_size=16, variance_top=100,
                                sensitivity_top=30, top_k=10)
    models = CachedModels.load(cfg)
    if args.fast:  # fast scores are only for dry runs; keep them out of the real cache
        models.cache_dir = config.CACHE / "attribution-fast"
    return models


def _llm(model_key: str, offline: bool, repeat: int = 0):
    if offline:
        from xtalk.offline import OfflineLLM

        return OfflineLLM()
    from xtalk.llm import TalkLLM

    return TalkLLM(model_key, salt="" if repeat == 0 else f"repeat-{repeat}")


def cmd_run(args) -> int:
    from xtalk import metrics
    from xtalk.llm import BudgetExceeded
    from xtalk.runner import VARIANTS, open_scene, run_conversation, write_rows

    _check_xcps_commit()
    with open(args.conversations, encoding="utf-8") as file:
        conversations = json.load(file)["conversations"]
    if args.only:
        wanted = set(args.only.split(","))
        conversations = [c for c in conversations if c["id"] in wanted]
    variants = args.variants.split(",")
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        print(f"unknown variant {unknown[0]}; use {', '.join(VARIANTS)}", file=sys.stderr)
        return 2
    model_keys = ["offline"] if args.offline else args.models.split(",")
    out_dir = config.RUNS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    results = out_dir / "turns.jsonl"
    done = set()
    if results.is_file():  # resume: skip conversations already written
        for row in metrics.load_rows(results):
            done.add((row["model"], row["variant"], row["repeat"], row["conversation"]))
    models = _models(args)
    scenes = {}
    try:
        for model_key in model_keys:
            for repeat in range(args.repeats):
                llm = _llm(model_key, args.offline, repeat)
                for variant in variants:
                    for conv in conversations:
                        key = (model_key, variant, repeat, conv["id"])
                        if key in done:
                            continue
                        if conv["scene"] not in scenes:
                            scenes[conv["scene"]] = open_scene(conv["scene"], models)
                        rows = run_conversation(conv, variant, scenes[conv["scene"]], llm, models,
                                                model_key=model_key, repeat=repeat)
                        write_rows(rows, results)
                        ok = sum(r["status"] == "ok" for r in rows)
                        cost = sum(r["cost_usd"] for r in rows)
                        print(f"{model_key} r{repeat} {variant:<10} {conv['id']:<18} "
                              f"{ok}/{len(rows)} ok  ${cost:.3f}", flush=True)
    except BudgetExceeded as err:
        print(f"stopped: {err}", file=sys.stderr)
    print(f"attribution: {models.hits} from cache, {models.misses} computed")
    return cmd_report(argparse.Namespace(run=str(out_dir)))


def cmd_report(args) -> int:
    from xtalk import metrics

    run = Path(args.run)
    scored = metrics.score(metrics.load_rows(run / "turns.jsonl"))
    follow = metrics.summarize(scored, follow_ups_only=True)
    every = metrics.summarize(scored, follow_ups_only=False)
    misses = metrics.failures(scored)
    text = (
        f"# Run {run.name}\n\n## Follow-up turns (turn 2 onwards)\n\n{metrics.markdown(follow)}\n"
        f"## All turns\n\n{metrics.markdown(every)}\n"
        f"## Memory variant: follow-ups answered about the wrong road user or moment\n\n"
        + ("\n".join(misses) or "(none)") + "\n"
    )
    (run / "report.md").write_text(text, encoding="utf-8")
    with open(run / "scored.jsonl", "w", encoding="utf-8") as file:
        for row in scored:
            file.write(json.dumps(row, default=str) + "\n")
    print(text)
    return 0


def cmd_judge(args) -> int:
    from xtalk import metrics
    from xtalk.judge import judge_rows
    from xtalk.llm import TalkLLM

    run = Path(args.run)
    rows = metrics.load_rows(run / "turns.jsonl")
    judge_rows(rows, TalkLLM(config.load_config()["judge_model"]))
    with open(run / "turns.jsonl", "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, default=str) + "\n")
    return cmd_report(args)


def cmd_spend(args) -> int:
    from xtalk.llm import ledger_total

    total, budget = ledger_total(), config.budget_usd()
    print(f"spent ${total:.2f} of ${budget:.2f} ({100 * total / budget:.1f}%)")
    return 0


def cmd_models(args) -> int:
    from openai import OpenAI

    key = config.api_key()
    if key is None:
        print("OPENAI_API_KEY is not set (conversation_memory/.env)", file=sys.stderr)
        return 2
    ids = sorted(m.id for m in OpenAI(api_key=key).models.list())
    for model_id in ids:
        if args.all or any(s in model_id for s in ("gpt-4o", "sol", "gpt-6", "gpt-5")):
            print(model_id)
    return 0


def cmd_chat(args) -> int:
    """Talk to the memory variant on one scene. "@7.5 text" asks at 7.5 s; plain text asks 1 s
    after the previous question; "quit" ends."""
    from xtalk.runner import open_scene, run_conversation

    models = _models(args)
    scene = open_scene(args.scene, models)
    llm = _llm(args.model, args.offline)
    turns, clock = [], 0.0
    print(f"{args.scene}: {scene.ctx.num_frames * scene.ctx.dt_s:.1f} s drive. Ask away.")
    while True:
        try:
            line = input(f"[{clock:.1f}s] you> ").strip()
        except EOFError:
            break
        if not line or line == "quit":
            break
        if line.startswith("@"):
            stamp, _, line = line[1:].partition(" ")
            clock = float(stamp)
        else:
            clock = min(clock + 1.0, (scene.ctx.num_frames - 1) * scene.ctx.dt_s)
        turns.append({"text": line, "asked_at": clock})
        # Replays the whole conversation each turn; cached calls and scores make that free.
        rows = run_conversation({"id": "chat", "scene": args.scene, "turns": turns}, "memory",
                                scene, llm, models, model_key=args.model)
        last = rows[-1]
        res = last["resolution"]
        print(f"  (about agent {last['used_agent']} at frame {last['used_frame']}; "
              f"{res.get('agent_source')}/{res.get('frame_source')}; {last['latency_s']} s)")
        if last["update"]:
            print(f"  {last['update']}")
        print(f"car> {last['answer'] or last['error']}\n")
    return 0


def cmd_nuplan_scan(args) -> int:
    from xtalk import nuplan

    path = Path(args.path).expanduser()
    dbs = sorted(path.glob("*.db")) if path.is_dir() else [path]
    if not dbs:
        print(f"no .db files in {path}", file=sys.stderr)
        return 2
    found = []
    for db_path in dbs:
        try:
            db = nuplan.connect(db_path)
        except nuplan.NotANuPlanDB as err:
            print(f"skipped: {err}", file=sys.stderr)
            continue
        with db:
            best = nuplan.candidates(db, args.duration)[: args.per_log]
        found += [(c, db_path) for c in best]
    found.sort(key=lambda item: (-(item[0].slowdowns + 2 * item[0].stops), item[0].heading_change_deg))
    for candidate, db_path in found[: args.top]:
        print(f"{db_path}\n    {candidate.line()}")
    return 0


def cmd_nuplan_convert(args) -> int:
    from xtalk import nuplan

    with nuplan.connect(args.db) as db:
        scene = nuplan.convert(db, args.start, args.duration, args.name)
    path = nuplan.save(scene, config.ROOT / "scenes" / args.name)
    print(f"wrote {path}: {scene['num_frames']} frames, {len(scene['agents'])} road users")
    print(scene["description"])
    if args.run_models:
        from xcps.explain.pipeline import ensure_model_outputs

        from xtalk.runner import scene_dirs

        scene_dir, outputs_dir = scene_dirs(args.name)
        ensure_model_outputs(scene_dir, outputs_dir, print)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="xtalk", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="play the benchmark conversations")
    run.add_argument("--models", default="gpt-4o,sol")
    run.add_argument("--variants", default="none,transcript,memory")
    run.add_argument("--conversations", default=str(config.ROOT / "benchmarks" / "conversations.json"))
    run.add_argument("--only", help="comma-separated conversation ids")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--name", default="main")
    run.add_argument("--offline", action="store_true", help="rule-based stand-in model, no key")
    run.add_argument("--fast", action="store_true", help="cheap attribution, for dry runs only")
    run.set_defaults(func=cmd_run)

    report = sub.add_parser("report", help="score a run")
    report.add_argument("run")
    report.set_defaults(func=cmd_report)

    judge = sub.add_parser("judge", help="LLM-grade a run's answers")
    judge.add_argument("run")
    judge.set_defaults(func=cmd_judge)

    sub.add_parser("spend", help="dollars spent so far").set_defaults(func=cmd_spend)

    models = sub.add_parser("models", help="model ids the API key can use")
    models.add_argument("--all", action="store_true")
    models.set_defaults(func=cmd_models)

    chat = sub.add_parser("chat", help="talk to the memory variant")
    chat.add_argument("--scene", default="red_light")
    chat.add_argument("--model", default="sol")
    chat.add_argument("--offline", action="store_true")
    chat.add_argument("--fast", action="store_true")
    chat.set_defaults(func=cmd_chat)

    nu = sub.add_parser("nuplan", help="long drives from nuPlan logs").add_subparsers(
        dest="nuplan_command", required=True)
    scan = nu.add_parser("scan", help="rank stretches of nuPlan logs worth converting")
    scan.add_argument("path", help="a .db file or a folder of them (splits/mini)")
    scan.add_argument("--duration", type=float, default=120.0)
    scan.add_argument("--per-log", type=int, default=3)
    scan.add_argument("--top", type=int, default=15)
    scan.set_defaults(func=cmd_nuplan_scan)
    conv = nu.add_parser("convert", help="write one stretch as an X-CPS scene in scenes/<name>")
    conv.add_argument("db")
    conv.add_argument("--start", type=float, required=True, help="seconds from the log's start")
    conv.add_argument("--duration", type=float, default=120.0)
    conv.add_argument("--name", required=True)
    conv.add_argument("--run-models", action="store_true", help="also run predictor and planner")
    conv.set_defaults(func=cmd_nuplan_convert)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
