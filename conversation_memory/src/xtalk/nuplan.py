"""Long drives from nuPlan, as X-CPS scenes.

The three X-CPS study scenes are 12.4 s long: too short for a conversation while the car keeps
driving. This module reads nuPlan's log databases (`.db`, SQLite) directly, with no devkit, and
writes stretches of 1 to 3 minutes in X-CPS's scene format, in the same `local` frame as X-CPS's
nuPlan training scenes (so the planner and predictor see data like their training data).

    xtalk nuplan scan ~/nuplan/dataset/nuplan-v1.1/splits/mini        # rank candidate stretches
    xtalk nuplan convert <log.db> --start 1234.5 --duration 120 --name nu_lv_01

Conversion rules (each is also written into the scene's `provenance.corrections`):

- frames: nuPlan's lidar sweeps (20 Hz) are thinned to 10 Hz, X-CPS's `dt_s` of 0.1 s;
- frame: positions relative to the ego's position just before the scene's first stored frame,
  axes as recorded (the `local` frame of X-CPS's training scenes); headings in degrees,
  counter-clockwise from +x;
- velocities: from positions by central differences over the 10 Hz frames, in the same axes
  (nuPlan's own velocity fields are not used, so their frame conventions cannot leak in);
- road users: vehicles and pedestrians; bicycles are typed `vehicle` (X-CPS knows two types);
  cones, barriers and other static objects are dropped; a road user is kept when it comes within
  `radius_m` of the ego for at least `min_frames` frames; ids are 1, 2, ... in order of closest
  approach, so low ids are the road users that mattered;
- camera group: from the road user's bearing to the ego when it is closest (front within 45
  degrees of the heading, then left, rear, right);
- traffic light: `traffic_light_command` is null. nuPlan records light states per lane connector,
  and telling which connector governs the ego needs the map; X-CPS's detector needs the camera
  images, which this conversion does not use. So within xtalk, light questions are left to the
  study scenes; the app's integration layer recovers the lights with the map
  (integration/traffic_lights.py).
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SOURCE_HZ_TOLERANCE = 0.2
REQUIRED = {
    "log": {"token", "location", "logfile"},
    "lidar_pc": {"token", "ego_pose_token", "timestamp"},
    "ego_pose": {"token", "timestamp", "x", "y", "qw", "qx", "qy", "qz"},
    "lidar_box": {"token", "lidar_pc_token", "track_token", "x", "y", "yaw"},
    "track": {"token", "category_token"},
    "category": {"token", "name"},
}
TYPES = {"vehicle": "vehicle", "bicycle": "vehicle", "pedestrian": "pedestrian"}
CAMERAS = ("front_camera", "left_camera", "rear_camera", "right_camera")


class NotANuPlanDB(ValueError):
    """The file lacks a table or column this converter reads."""


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    missing = []
    for table, columns in REQUIRED.items():
        have = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        if not have:
            missing.append(f"table {table}")
        else:
            missing += [f"{table}.{c}" for c in sorted(columns - have)]
    if missing:
        db.close()
        raise NotANuPlanDB(f"{path.name}: missing {', '.join(missing)}")
    return db


def _yaw(qw, qx, qy, qz) -> float:
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def _wrap_deg(a: np.ndarray) -> np.ndarray:
    return (a + 180.0) % 360.0 - 180.0


@dataclass
class Sweeps:
    """The ego's poses at 10 Hz: lidar sweep tokens, times (s) and x, y, heading (deg)."""

    tokens: list[bytes]
    t: np.ndarray
    xy: np.ndarray
    heading: np.ndarray
    log_name: str
    location: str


def sweeps(db: sqlite3.Connection) -> Sweeps:
    rows = db.execute(
        "SELECT lp.token, lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz "
        "FROM lidar_pc lp JOIN ego_pose ep ON lp.ego_pose_token = ep.token "
        "ORDER BY lp.timestamp"
    ).fetchall()
    if len(rows) < 3:
        raise NotANuPlanDB("fewer than three lidar sweeps")
    t = np.array([r[1] for r in rows], dtype=float) / 1e6
    step = max(1, round(0.1 / float(np.median(np.diff(t)))))  # 20 Hz -> every 2nd sweep
    rows = rows[::step]
    log = db.execute("SELECT logfile, location FROM log LIMIT 1").fetchone()
    return Sweeps(
        tokens=[r[0] for r in rows],
        t=np.array([r[1] for r in rows], dtype=float) / 1e6,
        xy=np.array([[r[2], r[3]] for r in rows], dtype=float),
        heading=np.degrees([_yaw(*r[4:8]) for r in rows]),
        log_name=str(log[0]) if log else "unknown",
        location=str(log[1]) if log else "unknown",
    )


def _velocity(xy: np.ndarray, valid: np.ndarray, dt: float) -> np.ndarray:
    """Central differences where both neighbours are observed, one-sided at the edges of a run."""
    v = np.zeros_like(xy)
    n = len(xy)
    for i in range(n):
        if not valid[i]:
            continue
        prev_ok = i > 0 and valid[i - 1]
        next_ok = i < n - 1 and valid[i + 1]
        if prev_ok and next_ok:
            v[i] = (xy[i + 1] - xy[i - 1]) / (2 * dt)
        elif next_ok:
            v[i] = (xy[i + 1] - xy[i]) / dt
        elif prev_ok:
            v[i] = (xy[i] - xy[i - 1]) / dt
    return v


def _camera(dx: float, dy: float, heading_deg: float) -> str:
    bearing = _wrap_deg(np.array(math.degrees(math.atan2(dy, dx)) - heading_deg))
    index = int(((float(bearing) + 45.0) % 360.0) // 90.0)  # 0 front, 1 left, 2 rear, 3 right
    return CAMERAS[index]


# --- choosing stretches ----------------------------------------------------------------------


@dataclass
class Candidate:
    log: str
    start_s: float  # seconds from the log's first sweep
    duration_s: float
    heading_change_deg: float
    mean_speed: float
    min_speed: float
    slowdowns: int  # times the ego lost more than 2 m/s within 2 s
    stops: int

    def line(self) -> str:
        return (f"{self.log}  --start {self.start_s:.1f} --duration {self.duration_s:.0f}   "
                f"turn {self.heading_change_deg:5.1f} deg  speed {self.mean_speed:4.1f} m/s "
                f"(min {self.min_speed:4.1f})  slowdowns {self.slowdowns}  stops {self.stops}")


def candidates(db: sqlite3.Connection, duration_s: float = 120.0, stride_s: float = 15.0,
               max_turn_deg: float = 25.0) -> list[Candidate]:
    """Stretches of `duration_s` that stay nearly straight (the planner was trained on such
    driving) and have something happen in them (slow-downs, stops), best first."""
    s = sweeps(db)
    n = int(round(duration_s / 0.1)) + 20  # with the 2 s history pad
    speed = np.linalg.norm(_velocity(s.xy, np.ones(len(s.xy), bool), 0.1), axis=1)
    out = []
    for start in range(20, len(s.t) - n, int(stride_s / 0.1)):
        window = slice(start, start + n)
        headings = np.unwrap(np.radians(s.heading[window]))
        turn = float(np.degrees(headings.max() - headings.min()))
        if turn > max_turn_deg:
            continue
        v = speed[window]
        drops = sum(1 for i in range(0, len(v) - 20, 10) if v[i] - v[i + 20] > 2.0)
        stops = int(np.sum((v[1:] < 0.5) & (v[:-1] >= 0.5)))
        out.append(Candidate(s.log_name, round(float(s.t[start] - s.t[0]), 1), duration_s,
                             round(turn, 1), round(float(v.mean()), 1), round(float(v.min()), 1),
                             drops, stops))
    return sorted(out, key=lambda c: (-(c.slowdowns + 2 * c.stops), c.heading_change_deg))


# --- conversion ------------------------------------------------------------------------------


def convert(db: sqlite3.Connection, start_s: float, duration_s: float, scene_id: str,
            history_pad: int = 20, radius_m: float = 50.0, min_frames: int = 10) -> dict:
    """One stretch of a log as an X-CPS scene dict (validate it with X-CPS before saving)."""
    s = sweeps(db)
    first = int(np.searchsorted(s.t - s.t[0], start_s))
    first = max(first, history_pad + 1)
    num_frames = int(round(duration_s / 0.1))
    end = first + num_frames
    if end > len(s.t):
        raise ValueError(f"the log has {len(s.t) * 0.1:.0f} s; {start_s}+{duration_s} s does not fit")
    frames = range(first - history_pad, end)
    origin = s.xy[first - history_pad - 1]
    ego_xy = s.xy[first - history_pad:end] - origin
    total = len(frames)
    ego_valid = np.ones(total, bool)
    ego_v = _velocity(ego_xy, ego_valid, 0.1)
    ego_heading = _wrap_deg(s.heading[first - history_pad:end])

    index = {token: i for i, token in enumerate(s.tokens[first - history_pad:end])}
    placeholders = ",".join("?" * len(index))
    boxes = db.execute(
        "SELECT lb.lidar_pc_token, lb.track_token, lb.x, lb.y, lb.yaw, c.name "
        "FROM lidar_box lb JOIN track tr ON lb.track_token = tr.token "
        "JOIN category c ON tr.category_token = c.token "
        f"WHERE lb.lidar_pc_token IN ({placeholders})",
        list(index),
    ).fetchall()
    tracks: dict[bytes, dict] = {}
    for sweep, track, x, y, yaw, category in boxes:
        kind = TYPES.get(str(category))
        if kind is None:
            continue
        entry = tracks.setdefault(track, {"type": kind, "xy": np.zeros((total, 2)),
                                          "heading": np.zeros(total), "valid": np.zeros(total, bool)})
        i = index[sweep]
        entry["xy"][i] = (x - origin[0], y - origin[1])
        entry["heading"][i] = math.degrees(yaw)
        entry["valid"][i] = True

    kept = []
    for token, entry in tracks.items():
        valid = entry["valid"]
        distance = np.where(valid, np.linalg.norm(entry["xy"] - ego_xy, axis=1), np.inf)
        if np.sum(distance <= radius_m) < min_frames:
            continue
        closest = int(np.argmin(distance))
        dx, dy = entry["xy"][closest] - ego_xy[closest]
        kept.append((float(distance[closest]), token, entry, _camera(dx, dy, ego_heading[closest])))
    kept.sort(key=lambda item: item[0])

    agents = []
    for agent_id, (_, token, entry, camera) in enumerate(kept, start=1):
        valid = entry["valid"]
        v = _velocity(entry["xy"], valid, 0.1)
        agents.append({
            "id": agent_id, "type": entry["type"], "camera": camera,
            "token": token.hex() if isinstance(token, bytes) else str(token),
            "track": _track(entry["xy"], _wrap_deg(entry["heading"]), v, valid),
        })
    speed = np.linalg.norm(ego_v[history_pad:], axis=1)
    counts = {kind: sum(a["type"] == kind for a in agents) for kind in ("vehicle", "pedestrian")}
    return {
        "schema_version": "2.0",
        "scene_id": scene_id,
        "description": (
            f"A {duration_s:.0f} s nuPlan drive in {s.location} ({s.log_name}, from {start_s:.0f} s): "
            f"the ego averages {speed.mean():.1f} m/s (min {speed.min():.1f}) among "
            f"{counts['vehicle']} vehicles and {counts['pedestrian']} pedestrians."
        ),
        "dt_s": 0.1,
        "num_frames": num_frames,
        "history_pad": history_pad,
        "coordinate_frame": "local",
        "ego": _track(ego_xy, ego_heading, ego_v, ego_valid),
        "agents": agents,
        "traffic_light_command": None,
        "provenance": {
            "source": {
                "dataset": "nuplan", "log": s.log_name, "location": s.location,
                "start_s": start_s, "duration_s": duration_s,
                "initial_timestamp_us": int(round(s.t[first] * 1e6)),
                # map coordinates of the scene's (0, 0): scene = map - origin_xy, no rotation
                "origin_xy": [round(float(origin[0]), 3), round(float(origin[1]), 3)],
            },
            "edits": [],
            "corrections": [
                "lidar sweeps thinned from 20 Hz to 10 Hz",
                "velocities computed from positions by central differences",
                "bicycles typed as vehicle; static objects dropped",
                f"road users kept within {radius_m:.0f} m of the ego for at least {min_frames} frames",
                "camera group from the bearing at closest approach",
                "traffic_light_command left null (needs the map)",
            ],
        },
    }


def _track(xy, heading, v, valid) -> dict:
    zero = ~valid
    xy, heading, v = xy.copy(), heading.copy(), v.copy()
    xy[zero], heading[zero], v[zero] = 0.0, 0.0, 0.0
    return {
        "x": [round(float(a), 3) for a in xy[:, 0]],
        "y": [round(float(a), 3) for a in xy[:, 1]],
        "heading": [round(float(a), 2) for a in heading],
        "vx": [round(float(a), 3) for a in v[:, 0]],
        "vy": [round(float(a), 3) for a in v[:, 1]],
        "valid": [bool(a) for a in valid],
    }


def save(scene: dict, out_dir: Path) -> Path:
    """Validate with X-CPS's own checker and write `<out_dir>/scene.json`."""
    import json

    from xcps.data.io import validate_scene_dict

    problems = validate_scene_dict(scene)
    if problems:
        raise ValueError("the converted scene is invalid:\n" + "\n".join(problems[:20]))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "scene.json"
    path.write_text(json.dumps(scene), encoding="utf-8")
    return path
