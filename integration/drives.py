"""Mock D's drives from conversation_memory's nuPlan scenes, and the events found in them.

`page_drive(name)` reads one built drive (`conversation_memory/scenes/<name>/scene.json` and X-CPS's
model outputs in `conversation_memory/outputs/<name>/`, see setup_drives.py) through X-CPS's own
`SceneContext`, and returns it in mock D's drive shape (mocks/mock-d-data/drive.js documents it):
the recorded tracks, the planner's 0.5 s plan per frame, the detector scores when there are any, plus

- `events`: what happens in the drive, found from the tracks by the rules of docs/INTEGRATION.md
  section 3 (`detect_events`), with the level each sets (active / notable) and, for the ones worth
  saying unasked, a one-line proactive explanation written from the same numbers (no LLM);
- `traffic_light_command` and `lights`: the car's recorded traffic light per frame and every
  signalled lane connector around it (traffic_lights.py; only when it has been extracted), with
  `light_events` for the red lights the car meets and the greens it moves off on;
- `suggestions`: questions a passenger might ask around each event, for the page's suggestion
  buttons; they are sent to the live backend like any typed question (no scripted answers).

The result is cached next to the model outputs (`mockd_drive.json`, a couple of seconds to make),
rebuilt when the scene, the planner output, the map file or the traffic lights change.

    python -m integration.drives nu_01          # prints the events found
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

import integration.session  # noqa: F401  (puts the project folders on sys.path)

CACHE_NAME = "mockd_drive.json"
CACHE_VERSION = 5
DRAW_RADIUS_M = 90.0  # road users farther than this from the car are not sent to the page

# thresholds (docs/INTEGRATION.md section 3; nuPlan velocities are differenced positions, so the
# ego's acceleration is smoothed over ACCEL_WINDOW frames each side)
ACCEL_WINDOW = 5
HARD_BRAKE = -3.0       # m/s^2
SLOWING = -1.2          # m/s^2, sustained
SLOWING_MIN_DV = 2.0    # m/s lost over the stretch, else it is not worth a mention
STOPPED_V = 0.3         # m/s
MOVING_V = 1.5          # m/s
SAME_LANE_M = 2.0
ADJACENT_M = (2.0, 6.0)
CUT_IN_AHEAD_M = 25.0
CROSSING_LAT_V = 3.0    # m/s across our heading
CROSSING_AHEAD_M = (3.0, 40.0)
CROSSING_SIDE_M = 8.0
PED_AHEAD_M = (0.0, 15.0)
PED_SIDE_M = 4.0
LEAD_GAP_S = 1.0        # time gap to the car ahead
MIN_FRAMES = 3
MERGE_GAP = 10          # frames: two runs of the same event this close are one event


# ------------------------------------------------------------------------------------- reading
def open_drive(name: str):
    from xcps.explain.context import open_context
    from xtalk.runner import scene_dirs

    scene_dir, outputs_dir = scene_dirs(name)
    if not (scene_dir / "scene.json").is_file():
        raise FileNotFoundError(f"drive {name!r} is not built: python -m integration.setup_drives --only {name}")
    return open_context(scene_dir, "default", outputs_dir), scene_dir, outputs_dir


def _rows(track, hp: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(track.data[hp:hp + n], dtype=float), np.asarray(track.valid[hp:hp + n], dtype=bool)


def _r(v, nd=2):
    return round(float(v), nd)


# ------------------------------------------------------------------------------------- geometry
def _ego_frame(ego: np.ndarray, xy: np.ndarray, vxy: np.ndarray):
    """forward, left offsets and lateral velocity of points relative to the ego, per frame."""
    h = np.radians(ego[:, 2])
    c, s = np.cos(h), np.sin(h)
    dx, dy = xy[:, 0] - ego[:, 0], xy[:, 1] - ego[:, 1]
    fwd = dx * c + dy * s
    left = -dx * s + dy * c
    v_lat = -vxy[:, 0] * s + vxy[:, 1] * c
    v_fwd = vxy[:, 0] * c + vxy[:, 1] * s
    return fwd, left, v_lat, v_fwd


def _runs(mask: np.ndarray, min_len=MIN_FRAMES, merge=MERGE_GAP) -> list[tuple[int, int]]:
    """[f0, f1] runs of True, short gaps merged, short runs dropped."""
    runs, start = [], None
    for f, on in enumerate(mask):
        if on and start is None:
            start = f
        elif not on and start is not None:
            runs.append([start, f - 1])
            start = None
    if start is not None:
        runs.append([start, len(mask) - 1])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= merge:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged if b - a + 1 >= min_len]


# ------------------------------------------------------------------------------------- events
def detect_events(ctx) -> list[dict]:
    """Events in the drive, from the recorded tracks (and the planner's plan for the ego).

    Each: {kind, f0, f1, level, agent (or null), proactive, title, text}. `text` is the unprompted
    explanation the page offers when the event starts (numbers from the tracks, no LLM)."""
    scene, n, dt = ctx.scene, ctx.num_frames, ctx.dt_s
    hp = scene.history_pad
    ego, _ = _rows(scene.ego, hp, n)
    v = np.hypot(ego[:, 3], ego[:, 4])
    w = ACCEL_WINDOW
    acc = np.zeros(n)
    for f in range(n):
        a, b = max(0, f - w), min(n - 1, f + w)
        acc[f] = (v[b] - v[a]) / ((b - a) * dt) if b > a else 0.0
    events: list[dict] = []

    def add(kind, f0, f1, level, title, text, agent=None, proactive=True):
        events.append({"kind": kind, "f0": int(f0), "f1": int(f1), "level": level, "agent": agent,
                       "proactive": proactive, "title": title, "text": text})

    # the ego: hard braking, slowing, stopping and starting again
    for f0, f1 in _runs(acc < HARD_BRAKE):
        add("braking", f0, f1, "active", "Hard braking",
            f"We're braking hard: {v[f0]:.1f} to {v[min(f1 + w, n - 1)]:.1f} m/s, about "
            f"{abs(acc[f0:f1 + 1].min()):.1f} m/s² at the peak.", proactive=True)
    for f0, f1 in _runs(acc < SLOWING, min_len=10):
        lost = v[f0] - v[min(f1 + w, n - 1)]
        if lost < SLOWING_MIN_DV or any(e["kind"] == "braking" and e["f0"] <= f1 and e["f1"] >= f0 for e in events):
            continue
        add("slowing", f0, f1, "notable", "Slowing down",
            f"We're slowing down, from {v[f0]:.1f} to {v[min(f1 + w, n - 1)]:.1f} m/s.")
    stopped = v < STOPPED_V
    for f0, f1 in _runs(stopped, min_len=15, merge=5):
        add("stopped", f0, f1, "notable", "Stopped",
            f"We've come to a stop{' and are waiting' if (f1 - f0) * dt > 3 else ''}.",
            proactive=(f1 - f0) * dt > 3)
        nxt = next((g for g in range(f1 + 1, n) if v[g] > MOVING_V), None)
        if nxt is not None and f1 < n - 1:
            add("starting", f1 + 1, min(nxt + 10, n - 1), "notable", "Moving off again",
                f"We're moving again after stopping for {(f1 - f0 + 1) * dt:.0f} s.", proactive=False)

    # road users: cut-in, crossing, a pedestrian near our path, following closely
    lead_gap = np.full(n, np.inf)
    lead_id = np.full(n, -1)
    for agent in scene.agents:
        rows, valid = _rows(agent.track, hp, n)
        if not valid.any():
            continue
        fwd, left, v_lat, _ = _ego_frame(ego, rows[:, :2], rows[:, 3:5])
        fwd, left = np.where(valid, fwd, np.nan), np.where(valid, left, np.nan)
        with np.errstate(invalid="ignore"):
            same = valid & (np.abs(left) < SAME_LANE_M) & (fwd > 0)
            closer = same & (fwd < lead_gap)
        lead_gap = np.where(closer, fwd, lead_gap)
        lead_id = np.where(closer, agent.id, lead_id)
        if agent.type == "pedestrian":
            with np.errstate(invalid="ignore"):
                near = valid & (fwd > PED_AHEAD_M[0]) & (fwd < PED_AHEAD_M[1]) & (np.abs(left) < PED_SIDE_M)
            for f0, f1 in _runs(near, min_len=5):
                add("pedestrian", f0, f1, "active" if v[f0] > 2 else "notable",
                    "Pedestrian near our path",
                    f"There's a pedestrian {fwd[f0]:.0f} m ahead, {abs(left[f0]):.0f} m "
                    f"{'left' if left[f0] > 0 else 'right'} of our path; we're at {v[f0]:.1f} m/s.",
                    agent=int(agent.id))
            continue
        with np.errstate(invalid="ignore"):
            crossing = valid & (np.abs(v_lat) > CROSSING_LAT_V) & (fwd > CROSSING_AHEAD_M[0]) \
                & (fwd < CROSSING_AHEAD_M[1]) & (np.abs(left) < CROSSING_SIDE_M)
        for f0, f1 in _runs(crossing):
            add("crossing", f0, f1, "active", "Vehicle crossing ahead",
                f"A vehicle is crossing {fwd[f0]:.0f} m ahead, moving sideways at "
                f"{abs(v_lat[f0]):.1f} m/s; we're at {v[f0]:.1f} m/s.", agent=int(agent.id))
        # cut-in: from the next lane into ours, ahead and close
        for f in range(10, n):
            if not (valid[f] and valid[f - 10]):
                continue
            was, now = abs(left[f - 10]), abs(left[f])
            if ADJACENT_M[0] <= was <= ADJACENT_M[1] and now < SAME_LANE_M and 0 < fwd[f] < CUT_IN_AHEAD_M:
                if not any(e["kind"] == "cutin" and e["agent"] == agent.id for e in events):
                    add("cutin", f - 10, min(f + 10, n - 1), "active", "Vehicle cutting in",
                        f"A vehicle is moving into our lane {fwd[f]:.0f} m ahead; we're at {v[f]:.1f} m/s.",
                        agent=int(agent.id))
                break
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_s = np.where(v > 2.0, lead_gap / np.maximum(v, 0.1), np.inf)
    for f0, f1 in _runs(gap_s < LEAD_GAP_S, min_len=10):
        add("following", f0, f1, "notable", "Following closely",
            f"The vehicle ahead is {lead_gap[f0]:.0f} m away, {gap_s[f0]:.1f} s at our speed.",
            agent=int(lead_id[f0]), proactive=False)

    # keep the timeline readable: at most one event of a kind per 5 s, active ones first
    events.sort(key=lambda e: (e["f0"], e["level"] != "active"))
    kept: list[dict] = []
    for e in events:
        if any(k["kind"] == e["kind"] and abs(k["f0"] - e["f0"]) < 50 for k in kept):
            continue
        kept.append(e)
    return kept


SUGGEST = {
    "braking": ["Why are we braking so hard?", "What made the car brake?"],
    "slowing": ["Why are we slowing down?"],
    "stopped": ["Why did we stop?", "What are we waiting for?"],
    "starting": ["Why did we start moving again?"],
    "crossing": ["Is that car going to hit us?", "Did the car see the vehicle crossing ahead?"],
    "cutin": ["Why did that car cut in front of us?", "Are we going to hit that car?"],
    "pedestrian": ["Did the car see that pedestrian?", "Is that pedestrian going to cross?"],
    "following": ["Aren't we too close to the car ahead?"],
    "red_light": ["Why are we stopping?", "Is the light red?"],
    "green_light": ["Why are we going now?"],
}


def light_events(lights: dict, v: np.ndarray, dt: float) -> list[dict]:
    """A red light ahead (from when the car's light is red), and moving off on green."""
    cmd, stop = lights["command"], lights["stop_m"]
    n, out = len(cmd), []
    red = np.array([c == "red" for c in cmd])
    for f0, f1 in _runs(red, min_len=10, merge=5):
        d = stop[f0]
        out.append({"kind": "red_light", "f0": f0, "f1": f1, "level": "active" if v[f0] > 2 else "notable",
                    "agent": None, "proactive": True, "title": "Red light",
                    "text": f"Our light is red{f', its stop line {d:.0f} m ahead' if d and d > 1 else ''}; "
                            f"we're at {v[f0]:.1f} m/s."})
        g = next((k for k in range(f1 + 1, min(f1 + 20, n)) if cmd[k] is not None), None)
        if g is not None and cmd[g] == "green" and v[f1] < MOVING_V and (f1 - f0 + 1) * dt >= 3:
            out.append({"kind": "green_light", "f0": g, "f1": min(g + 30, n - 1), "level": "notable",
                        "agent": None, "proactive": True, "title": "Light turned green",
                        "text": f"Our light turned green after {(f1 - f0 + 1) * dt:.0f} s on red."})
    return out


def suggestions(events: list[dict], n: int, dt: float) -> list[dict]:
    """Questions that fit each event (shown from its start to 6 s after), plus a general one
    while nothing is happening."""
    out = []
    for i, e in enumerate(events):
        for k, text in enumerate(SUGGEST.get(e["kind"], [])):
            out.append({"id": f"s{i}_{k}", "text": text, "from": round(e["f0"] * dt, 1),
                        "to": round(min((e["f1"] + 60), n - 1) * dt, 1),
                        "at": round(e["f0"] * dt + 1.0 + 2.0 * k, 1), "event": i})
    busy = np.zeros(n, dtype=bool)
    for e in events:
        busy[e["f0"]:e["f1"] + 1] = True
    for j, (f0, f1) in enumerate(_runs(~busy, min_len=80, merge=0)):
        out.append({"id": f"c{j}", "text": "What is the car paying attention to right now?",
                    "from": round(f0 * dt, 1), "to": round(f1 * dt, 1), "at": round(f0 * dt + 3.0, 1), "event": None})
        out.append({"id": f"c{j}b", "text": "Why are we going this speed?",
                    "from": round(f0 * dt, 1), "to": round(f1 * dt, 1), "at": round(f0 * dt + 30.0, 1), "event": None})
    return sorted(out, key=lambda s: s["at"])


# ------------------------------------------------------------------------------------- the page's shape
def map_link(name: str) -> dict | None:
    """The real road map under the drive (setup_map.py), when it has been built."""
    from integration import setup_map

    return setup_map.map_link(name)


def build_page_drive(name: str) -> dict:
    ctx, scene_dir, outputs_dir = open_drive(name)
    scene, n = ctx.scene, ctx.num_frames
    hp = scene.history_pad
    ego, _ = _rows(scene.ego, hp, n)
    agents = []
    for agent in scene.agents:
        rows, valid = _rows(agent.track, hp, n)
        near = valid & (np.hypot(rows[:, 0] - ego[:, 0], rows[:, 1] - ego[:, 1]) <= DRAW_RADIUS_M)
        if not near.any():
            continue
        agents.append({"id": int(agent.id), "type": agent.type, "camera": agent.camera,
                       "track": [[_r(x) for x in (r[0], r[1], r[2], r[3], r[4])] if ok else None
                                 for r, ok in zip(rows, near)]})
    plan, missing_plan = [], 0
    for f in range(n):
        try:
            plan.append([[_r(p[0]), _r(p[1])] for p in ctx.ego_plan(f)])
        except LookupError:
            plan.append(None)
            missing_plan += 1
    try:
        red = [_r(ctx.red_light_probability(f), 3) for f in range(n)]
    except LookupError:
        red = None  # nuPlan scenes carry no camera images, so the detector has no scores
    from integration import traffic_lights

    lights = traffic_lights.load(name)
    events = detect_events(ctx)
    if lights is not None and len(lights["command"]) == n:
        v = np.hypot(ego[:, 3], ego[:, 4])
        events = sorted(events + light_events(lights, v, ctx.dt_s), key=lambda e: (e["f0"], e["level"] != "active"))
    else:
        lights = None
    command = lights["command"] if lights else (list(scene.traffic_light_command) if scene.traffic_light_command else None)
    source = scene.provenance.get("source", {})
    return {
        "scene_id": scene.scene_id, "description": scene.description, "dt_s": ctx.dt_s,
        "num_frames": n, "coordinate_frame": scene.coordinate_frame, "synthetic": False,
        **({"map": link} if (link := map_link(name)) else {}),
        "source": {k: source.get(k) for k in ("dataset", "log", "location", "start_s", "origin_xy") if k in source},
        "ego": [[_r(x) for x in r] for r in ego],
        "agents": agents,
        "traffic_light_command": command,
        "lights": {k: lights[k] for k in ("connectors", "ego_light", "stop_m", "notes", "source")} if lights else None,
        "red_probability": red,
        "plan": plan,
        "plan_missing_frames": missing_plan,
        "events": events,
        "suggestions": suggestions(events, n, ctx.dt_s),
    }


def page_drive(name: str) -> dict:
    """`build_page_drive`, cached next to the drive's model outputs."""
    from xtalk.runner import scene_dirs

    scene_dir, outputs_dir = scene_dirs(name)
    cache = outputs_dir / CACHE_NAME
    from integration.setup_map import MAP_FILE

    stamp = [CACHE_VERSION] + [int(p.stat().st_mtime) if p.is_file() else 0
                               for p in (scene_dir / "scene.json", outputs_dir / "planner.json", MAP_FILE,
                                         outputs_dir / "traffic_lights.json")]
    if cache.is_file():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if cached.get("_stamp") == stamp:
                return cached["drive"]
        except (OSError, ValueError):
            pass
    drive = build_page_drive(name)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"_stamp": stamp, "drive": drive}, separators=(",", ":")), encoding="utf-8")
    return drive


def main(argv=None) -> int:
    names = (argv if argv is not None else sys.argv[1:]) or ["nu_01"]
    for name in names:
        d = page_drive(name)
        print(f"{name}: {d['num_frames']} frames, {len(d['agents'])} road users drawn, "
              f"plan missing on {d['plan_missing_frames']} frames")
        for e in d["events"]:
            print(f"  {e['f0'] * d['dt_s']:6.1f}-{e['f1'] * d['dt_s']:6.1f} s  {e['level']:8s} {e['title']}"
                  f"{' (agent ' + str(e['agent']) + ')' if e['agent'] is not None else ''}: {e['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
