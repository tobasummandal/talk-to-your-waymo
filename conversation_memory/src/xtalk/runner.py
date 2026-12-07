"""Play scripted conversations through X-CPS, with and without memory.

Three ways to handle a turn (`VARIANTS`), all calling X-CPS's own pipeline with the same
language model, so the only difference is how the conversation is carried:

- `none`: X-CPS as published. Each question is read on its own, at the moment it is asked.
- `transcript`: the naive fix. The earlier questions and answers are pasted in front of the
  question text, and X-CPS reads the whole thing as the question.
- `memory`: this project. `memory.resolve` fills in the road user and moment a follow-up leaves
  out, an elliptical turn ("And agent 8?") keeps the previous question type, what changed in the
  scene since the last turn is recorded as `update` (shown before the answer in `xtalk chat`), and
  `memory.context.prompt_context` records the hand-off a prompt can build on.

Every turn writes one JSON line with what was asked, what X-CPS actually answered about (its
grounding and classification), the answer, the gold labels, and timing, tokens and cost.
"""

from __future__ import annotations

import dataclasses
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from xcps import paths as xpaths
from xcps.explain.context import open_context
from xcps.explain.pipeline import (
    AskedQuestion,
    ask_question,
    asked_question_id,
    ensure_model_outputs,
    explain_question,
)
from xcps.explain.query.classify import UnsupportedQuestion, classify
from xcps.explain.query.key_info import extract_key_info
from xcps.explain.question import Question

from xtalk import fast_planner, horizon_replan
from xtalk.memory import ConversationMemory, Turn, resolve
from xtalk.memory import snapshot as snap
from xtalk.memory.context import prompt_context

# Same results, less work: what-if answers replan only the 2 s they read, with the road users'
# forecasts batched (horizon_replan), and the planner's attention skips its huge intermediate
# tensors, which made attribution ~7x slower (fast_planner).
horizon_replan.install()
fast_planner.install()

VARIANTS = ("none", "transcript", "memory")


@dataclasses.dataclass
class Scene:
    """One opened scene, shared by every conversation and variant that uses it."""

    ctx: object
    timeline: list[dict]


def scene_dirs(name: str) -> tuple[Path, Path]:
    """The scene's folder and its model-output folder: this project's `scenes/` (converted
    nuPlan drives) first, then X-CPS's own `data/scenes/` (the three study scenes)."""
    from xtalk import config

    own = config.ROOT / "scenes" / name
    if (own / "scene.json").is_file():
        return own, config.ROOT / "outputs" / name
    return xpaths.data_dir() / "scenes" / name, xpaths.outputs_dir() / name


def open_scene(name: str, models, log=print) -> Scene:
    scene_dir, outputs_dir = scene_dirs(name)
    ensure_model_outputs(scene_dir, outputs_dir, log, models)
    ctx = open_context(scene_dir, "default", outputs_dir)
    return Scene(ctx, snap.timeline(ctx))


def _transcript_text(memory: ConversationMemory, text: str, asked_s: float) -> str:
    if not memory.turns:
        return text
    lines = ["Conversation so far (oldest first):"]
    for turn in memory.turns:
        lines.append(f"Passenger (at {memory.seconds(turn.asked_frame)} s): {turn.text}")
        lines.append(f"System: {turn.answer or '(no answer)'}")
    lines.append(f"Current question (asked at {asked_s} s): {text}")
    return "\n".join(lines)


def _read_memory(text, asked_s, clock_frame, ctx, memory, llm):
    """The memory variant's reading of a question: X-CPS's own reading, gaps filled from memory."""
    cls, unsupported = None, None
    # The two reading calls do not depend on each other: sent together, a turn waits for one.
    with ThreadPoolExecutor(max_workers=2) as pool:
        classified = pool.submit(classify, text, llm)
        key_future = pool.submit(extract_key_info, text, llm)
        try:
            cls = classified.result()
        except UnsupportedQuestion as err:
            unsupported = str(err)
        except ValueError as err:  # unreadable classification: an elliptical turn may still inherit
            unsupported = str(err)
        key = key_future.result()
    resolution = resolve(text, key, None if cls is None else cls.subcategory, memory,
                         clock_frame, ctx.num_frames)
    if resolution.elliptical:
        cls, unsupported = memory.focus.classification, None
    # memory's referent, or a numbered road user X-CPS's reading missed ("A114"), goes to grounding
    resolved = resolution.agent_source in ("memory_pronoun", "memory_other", "explicit")
    key = dataclasses.replace(
        key,
        timestamp=resolution.frame,
        agent_explicit_id=resolution.agent_id if resolved else key.agent_explicit_id,
        agent_is_fuzzy=key.agent_is_fuzzy and not resolved and resolution.agent_source != "ego",
    )
    question = Question(
        asked_question_id(text, asked_s), text,
        category=None if cls is None else cls.category,
        subcategory=None if cls is None else cls.subcategory,
        time_s=round(resolution.frame * ctx.dt_s, 2),
    )
    return AskedQuestion(question, cls, key, unsupported), resolution


def _grounded(result) -> tuple[int | None, int | None, str | None, str | None]:
    """The road user, frame and type X-CPS actually answered about, from its own records."""
    grounding = json.loads(result.artifacts.get("grounding.json") or "{}")
    classification = json.loads(result.artifacts.get("classification.json") or "{}")
    agent = grounding.get("agent_id", grounding.get("target_agent_id"))
    frame = grounding.get("timestamp")
    return (
        None if agent in (None, "") else int(agent),
        None if frame in (None, "") else int(frame),
        classification.get("category") or result.category or None,
        classification.get("subcategory") or result.subcategory or None,
    )


def run_conversation(conv: dict, variant: str, scene: Scene, llm, models, *, model_key: str,
                     repeat: int = 0) -> list[dict]:
    """Play one conversation; return one record per turn."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; use one of {VARIANTS}")
    ctx = scene.ctx
    memory = ConversationMemory(ctx.scene_id, ctx.dt_s)
    rows, previous_snapshot = [], None
    for index, step in enumerate(conv["turns"]):
        text, asked_s = step["text"], float(step["asked_at"])
        clock_frame = ctx.frame(asked_s)
        start, mark = time.perf_counter(), llm.mark()
        misses_before = getattr(models, "misses", 0)
        keep = set(memory.mentions)
        now = snap.take(ctx, clock_frame, keep)
        resolution, context, update = None, None, None
        if variant == "memory":
            asked, resolution = _read_memory(text, asked_s, clock_frame, ctx, memory, llm)
            keep |= {resolution.agent_id} - {None}
            now = snap.take(ctx, clock_frame, keep)
            at_question = snap.take(ctx, resolution.frame, keep)
            if previous_snapshot is not None:
                update = snap.update_message(previous_snapshot, now)
            context = prompt_context(memory, text, clock_frame, resolution.as_dict(), now,
                                     at_question, update, scene.timeline)
        else:
            shown = _transcript_text(memory, text, asked_s) if variant == "transcript" else text
            asked = ask_question(shown, asked_s, llm)
        result = explain_question("xcps", ctx, asked.question, llm, models=models, asked=asked)
        agent, frame, category, subcategory = _grounded(result)
        status = result.meta.get("status", "error")
        answer = result.answer
        turn = Turn(index, text, clock_frame, frame, agent, category, subcategory, answer, status,
                    ConversationMemory.cited(answer),
                    {} if resolution is None else resolution.as_dict(), update)
        memory.record(turn, asked.classification)
        previous_snapshot = now
        gold = step.get("gold", {})
        rows.append({
            "conversation": conv["id"], "scene": conv["scene"], "turn": index,
            "variant": variant, "model": model_key, "repeat": repeat,
            "text": text, "asked_at_s": asked_s,
            "gold_agent": gold.get("agent"), "gold_time_s": gold.get("time_s"),
            "gold_category": gold.get("category"),
            "used_agent": agent, "used_frame": frame,
            "used_category": category, "used_subcategory": subcategory,
            "status": status, "error": result.meta.get("error") or result.meta.get("note"),
            "answer": answer, "update": update, "cited_agents": turn.cited_agents,
            "resolution": turn.resolution, "context": context,
            "latency_s": round(time.perf_counter() - start, 3),
            "attribution_computed": getattr(models, "misses", 0) - misses_before,
            **llm.since(mark),
        })
    return rows


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
