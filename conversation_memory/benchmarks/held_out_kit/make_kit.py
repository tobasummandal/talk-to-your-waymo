"""Builds the held-out kit: one fact sheet per scene (what is where, each second) and the real
questions from the X-CPS user study, for an LLM or a person writing held-out conversations.

    ../../xcps-shared/.venv/bin/python benchmarks/held_out_kit/make_kit.py   (from conversation_memory)

Light: reads each scene's existing model outputs one scene at a time; no attribution.
"""

import json
import sys
from pathlib import Path

from xcps.explain.context import open_context

from xtalk.memory import snapshot as snap
from xtalk.runner import scene_dirs

KIT = Path(__file__).resolve().parent
XCPS = KIT.parents[2] / "external" / "xcps-shared"
STUDY = ["red_light", "crossing_vehicle", "multi_vehicle"]
LONG = ["nu_01", "nu_02", "nu_03", "nu_04"]


def fact_sheet(name: str, step_s: float, everyone: bool) -> str:
    scene_dir, outputs_dir = scene_dirs(name)
    ctx = open_context(scene_dir, "default", outputs_dir)
    step = max(1, round(step_s / ctx.dt_s))
    lines = [f"# {name}: {ctx.num_frames * ctx.dt_s:.1f} s, one line every {step_s:g} s",
             "", "Positions are from the car's point of view; distances in metres, speeds in m/s.",
             "Every road user in view is listed." if everyone else
             "Only road users within 60 m are listed (nearest 8).", ""]
    keep = [a.id for a in ctx.agents()] if everyone else ()
    for frame in range(0, ctx.num_frames, step):
        s = snap.take(ctx, frame, keep)
        users = "; ".join(f"agent {a}: {v.side} {v.distance_m:.0f} m, {v.speed_mps:.1f} m/s"
                          for a, v in sorted(s.agents.items(), key=lambda kv: kv[1].distance_m))
        lines.append(f"- {s.seconds:5.1f} s | car {s.ego_speed_mps:.1f} m/s | light {s.light}"
                     f" | {users or 'nobody nearby'}")
    return "\n".join(lines) + "\n"


def study_questions(raw: Path) -> list[dict]:
    out = []
    for line in raw.read_text().splitlines():
        q = json.loads(line)
        frame = q.get("frame")
        out.append({"scene": q["scene"], "text": q["query"], "agent": q.get("agent"),
                    "time_s": None if frame in (None, "") else int(frame) / 10})
    return out


if __name__ == "__main__":
    (KIT / "scene_facts").mkdir(exist_ok=True)
    for name in STUDY + LONG:
        (KIT / "scene_facts" / f"{name}.md").write_text(fact_sheet(name, 0.5 if name in STUDY else 2.0, name in STUDY))
        print("wrote", name, flush=True)
    if len(sys.argv) > 1:
        qs = study_questions(Path(sys.argv[1]))
        (KIT / "study_questions.json").write_text(json.dumps(qs, indent=1) + "\n")
        print(len(qs), "study questions")
