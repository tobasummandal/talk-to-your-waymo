"""Our own last stage: X-CPS's evidence, our prompt (docs/INTEGRATION.md section 2, option 1).

X-CPS reads the question, grounds it, runs attribution and the rule checks, and gathers its evidence
unchanged. Only its final explanation call is replaced: `StyledClient(defer=True)` holds that call
back, and `answer` sends our prompt (prompts/answer_system.md, prompts/answer_user.md) built from the
same evidence. Still one explanation call per question.

Two things in X-CPS's evidence mislead a language model, so they are rewritten here:

- **Coordinates.** "relative_position" and the predicted trajectories are offsets in the map's axes,
  not the car's. In red_light the car faces -x, so a vehicle 29 m behind and to the left appears as
  [28.8, -8.9], which models read as "ahead and to the right". Coordinate lists are removed and every
  road user is described in the car's own frame (ahead/behind, left/right, metres), now and predicted.
- **Timestamps.** X-CPS's "timestamp" fields hold frame numbers (70 for 7.0 s) and step indices. They
  are removed; the prompt states the moment in seconds.

Facts are not added: everything in the prompt comes from X-CPS's evidence or the recorded scene.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent / "prompts"
_DROP_KEYS = {"timestamp", "raw_image_path", "key_feature_path", "input_image", "data_size_bytes",
              "extraction_method", "data_structure_version", "processing_strategy",
              "generated_for", "has_sensor_trace", "window_start", "window_end"}
_COORDINATE_WORDS = ("position", "trajectory", "heading", "velocity", "relative_speed")


def _is_coordinates(value) -> bool:
    """A point {x, y}, a pair of numbers, or a list of them."""
    if isinstance(value, dict):
        return set(value) <= {"x", "y", "z"} and bool(value)
    if isinstance(value, (list, tuple)) and value:
        if all(isinstance(v, (int, float)) for v in value):
            return len(value) in (2, 3)
        return all(_is_coordinates(v) or isinstance(v, (int, float)) for v in value)
    return False


def clean_evidence(value):
    """X-CPS's evidence without map coordinates, frame timestamps and file bookkeeping."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in _DROP_KEYS:
                continue
            if any(word in key for word in _COORDINATE_WORDS) and (
                    _is_coordinates(item) or isinstance(item, list)):
                continue
            cleaned = clean_evidence(item)
            if cleaned not in ({}, [], None):
                out[key] = cleaned
        return out
    if isinstance(value, list):
        return [c for c in (clean_evidence(v) for v in value) if c not in ({}, [], None)]
    if isinstance(value, float):
        return round(value, 3)
    return value


def _offset(ego: dict, x: float, y: float) -> tuple[float, float]:
    """(metres ahead, metres to the left) of the point (x, y) from the ego."""
    h = math.radians(ego["heading"])
    dx, dy = x - float(ego["position"][0]), y - float(ego["position"][1])
    return dx * math.cos(h) + dy * math.sin(h), -dx * math.sin(h) + dy * math.cos(h)


def _place(forward: float, left: float) -> str:
    along = f"{abs(forward):.0f} m {'ahead' if forward >= 0 else 'behind'}"
    if abs(left) < 2.0:
        return along + ", same lane line"
    return f"{along}, {abs(left):.0f} m to the {'left' if left > 0 else 'right'}"


def road_users_in_car_frame(ctx, frame: int, agent_ids) -> list[str]:
    """One line per road user: where it is at `frame` and where the predictor expects it in
    0.5 s, both in the car's own frame. Ids not observed at `frame` are left out."""
    ego = ctx.ego_state(frame)
    lines = []
    for agent in sorted(set(agent_ids)):
        try:
            state = ctx.agent_state(agent, frame)
        except KeyError:
            continue
        if state is None:
            continue
        forward, left = _offset(ego, *map(float, state["position"]))
        line = (f"Agent {agent}: {_place(forward, left)}, moving at {float(state['speed']):.1f} m/s")
        try:
            prediction = ctx.agent_prediction(agent, frame)
        except (LookupError, KeyError):
            prediction = None
        if prediction is not None:
            pf, pl = _offset(ego, *map(float, prediction[-1]))
            line += f"; predicted in 0.5 s: {_place(pf, pl)} (relative to the car's position now)"
        lines.append(line)
    return lines


def _agents_in(value, found=None) -> set[int]:
    found = set() if found is None else found
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("agent_id", "agent") and isinstance(item, (int, str)) and str(item).isdigit():
                found.add(int(item))
            _agents_in(item, found)
    elif isinstance(value, list):
        for item in value:
            _agents_in(item, found)
    return found


def build_messages(question: str, asked_s: float, about_s: float, about_agent: int | None,
                   evidence: dict, ctx, frame: int, directive: str | None,
                   context: dict | None, light: str | None = None) -> list[dict]:
    """`light`: the car's traffic light at `frame` in a few words, when the drive records it
    (traffic_lights.light_words); it is added to the car's line."""
    agents = _agents_in(evidence) | ({about_agent} - {None})
    ego = ctx.ego_state(frame)
    recent = (context or {}).get("recent_turns") or []
    earlier = "\n".join(
        f"- at {t['asked_at_s']} s: {t['question']!r} -> answered about "
        f"{'Agent ' + str(t['agent_id']) if t['agent_id'] is not None else 'the car'} at {t['seconds']} s"
        for t in recent) or "(this is the first question)"
    fill = {
        "style": directive or "Clear and direct, about 3 sentences.",
        "question": question,
        "asked_s": f"{asked_s:g}",
        "about_s": f"{about_s:g}",
        "car": f"{float(ego['speed']):.1f} m/s ({float(ego['speed']) * 2.23694:.0f} mph)" + (f"; its traffic light (recorded): {light}" if light else ""),
        "road_users": "\n".join(road_users_in_car_frame(ctx, frame, agents)) or "(none in the evidence)",
        "update": (context or {}).get("update") or "(nothing new since the last question)",
        "earlier": earlier,
        "evidence": json.dumps(clean_evidence(evidence), ensure_ascii=False, indent=1),
    }
    system = (PROMPTS / "answer_system.md").read_text().format(**fill)
    user = (PROMPTS / "answer_user.md").read_text().format(**fill)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def evidence_of(result) -> dict:
    """The evidence X-CPS built its prompt from: the reduced form where it keeps one."""
    return result.evidence_minimal or result.evidence or {}
