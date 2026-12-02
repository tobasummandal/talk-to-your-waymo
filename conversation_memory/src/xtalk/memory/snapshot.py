"""The scene as it stood when a question was asked, and what changed between two moments.

The car keeps driving during a conversation, so by the time the passenger asks a follow-up the
scene may have moved on. Each turn takes a `Snapshot` at its clock frame; `changes` compares two
snapshots and `update_message` turns the differences into one sentence the answer can lead
with ("Update since 7.0 s: the traffic light turned red; Agent 2 moved from behind to your left.").
`timeline` runs the same comparison along the whole drive, giving the list of events that
"what happened earlier?" questions and the prompt can draw on.

Everything here reads the scene and X-CPS's model outputs only: no language model, no cost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

SPEED_CHANGE_MPS = 1.0  # an ego speed change smaller than this is not news
PLAN_CHANGE_MPS = 0.5  # a planned speed change beyond this reads as braking or speeding up
SIDE_LATERAL_M = 2.0  # a road user closer than this sideways counts as straight ahead/behind
RED = 0.5
NEARBY_M = 60.0  # road users farther than this are left out of a snapshot ...
MAX_NEARBY = 8  # ... and so are all but the nearest few: a nuPlan drive has 40-100 in view


@dataclass
class AgentView:
    distance_m: float
    side: str  # "ahead", "behind", "left", "right", "ahead-left", ...
    speed_mps: float


@dataclass
class Snapshot:
    frame: int
    seconds: float
    ego_speed_mps: float
    plan: str  # "keeping speed", "braking", "speeding up" or "unknown"
    light: str  # "red", "green", "unknown"
    red_probability: float | None
    agents: dict[int, AgentView] = field(default_factory=dict)

    @property
    def closest(self) -> int | None:
        if not self.agents:
            return None
        return min(self.agents, key=lambda a: self.agents[a].distance_m)

    def summary(self) -> str:
        parts = [f"t={self.seconds:.1f}s", f"ego {self.ego_speed_mps:.1f} m/s, plan: {self.plan}",
                 f"light: {self.light}"]
        for agent, view in sorted(self.agents.items(), key=lambda kv: kv[1].distance_m):
            parts.append(f"Agent {agent} {view.side} at {view.distance_m:.0f} m")
        return "; ".join(parts)


def _side(dx: float, dy: float, heading_deg: float) -> str:
    h = math.radians(heading_deg)
    forward = dx * math.cos(h) + dy * math.sin(h)
    lateral = -dx * math.sin(h) + dy * math.cos(h)  # positive = left
    along = "ahead" if forward >= 0 else "behind"
    if abs(lateral) < SIDE_LATERAL_M:
        return along
    across = "left" if lateral > 0 else "right"
    return across if abs(lateral) > abs(forward) else f"{along}-{across}"


def _plan(ctx, frame: int, speed: float) -> str:
    try:
        states = ctx.ego_plan_states(frame)
    except Exception:  # noqa: BLE001 - no plan at this frame (or no planner output)
        return "unknown"
    if states is None:
        return "unknown"
    end_speed = float(math.hypot(states[-1][3], states[-1][4]))
    if end_speed < speed - PLAN_CHANGE_MPS:
        return "braking"
    if end_speed > speed + PLAN_CHANGE_MPS:
        return "speeding up"
    return "keeping speed"


def take(ctx, frame: int, keep=()) -> Snapshot:
    """The scene at `frame` as the system saw it: the ego, the light, and the road users that
    matter for a conversation, namely the `MAX_NEARBY` nearest within `NEARBY_M` plus every
    road user in `keep` (those the conversation has mentioned) that is in view."""
    ego = ctx.ego_state(frame)
    speed = float(ego["speed"])
    ex, ey = (float(v) for v in ego["position"])
    agents = {}
    for info in ctx.agents():
        if not ctx.agent_observed(info.id, frame):
            continue
        state = ctx.agent_state(info.id, frame)
        if state is None:
            continue
        dx, dy = float(state["position"][0]) - ex, float(state["position"][1]) - ey
        agents[info.id] = AgentView(round(math.hypot(dx, dy), 1), _side(dx, dy, ego["heading"]),
                                    round(float(state["speed"]), 1))
    nearby = sorted((a for a in agents if agents[a].distance_m <= NEARBY_M),
                    key=lambda a: agents[a].distance_m)[:MAX_NEARBY]
    agents = {a: v for a, v in agents.items() if a in set(nearby) | set(keep)}
    commands = ctx.scene.traffic_light_command  # None for scenes without a commanded light
    command = None if commands is None else commands[frame]
    try:
        red = float(ctx.red_light_probability(frame))
    except Exception:  # noqa: BLE001 - no detector output for this scene
        red = None
    light = command if command in ("red", "green") else ("red" if red is not None and red > RED else "unknown")
    return Snapshot(frame, round(frame * ctx.dt_s, 2), round(speed, 1), _plan(ctx, frame, speed),
                    light, red, agents)


def changes(before: Snapshot, after: Snapshot) -> list[str]:
    """What is different at `after` compared with `before`, most important first."""
    out = []
    if after.light != before.light:
        out.append(f"the traffic light is now {after.light}")
    if after.plan != before.plan and "unknown" not in (after.plan, before.plan):
        out.append(f"the car is now {after.plan} (it was {before.plan})")
    delta = after.ego_speed_mps - before.ego_speed_mps
    if abs(delta) >= SPEED_CHANGE_MPS:
        out.append(f"the car {'sped up' if delta > 0 else 'slowed'} from "
                   f"{before.ego_speed_mps:.1f} to {after.ego_speed_mps:.1f} m/s")
    for agent in sorted(set(after.agents) - set(before.agents)):
        view = after.agents[agent]
        out.append(f"Agent {agent} is now nearby, {view.side} at {view.distance_m:.0f} m")
    for agent in sorted(set(before.agents) - set(after.agents)):
        out.append(f"Agent {agent} is no longer nearby")
    for agent in sorted(set(before.agents) & set(after.agents)):
        if before.agents[agent].side != after.agents[agent].side:
            out.append(f"Agent {agent} moved from {before.agents[agent].side} "
                       f"to {after.agents[agent].side}")
    return out


def update_message(before: Snapshot, after: Snapshot) -> str | None:
    """One sentence about what changed since `before`, or None when nothing did."""
    found = changes(before, after)
    if not found:
        return None
    return f"Update since {before.seconds:.1f} s: " + "; ".join(found) + "."


def timeline(ctx, step: int = 5) -> list[dict]:
    """The drive's events, found by comparing snapshots `step` frames apart."""
    events, previous = [], None
    for frame in range(0, ctx.num_frames, step):
        current = take(ctx, frame)
        if previous is not None:
            for text in changes(previous, current):
                events.append({"frame": frame, "seconds": current.seconds, "event": text})
        previous = current
    return events
