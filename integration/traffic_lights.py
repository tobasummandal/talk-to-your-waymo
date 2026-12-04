"""The traffic lights of mock D's nuPlan drives, as recorded: which light governs the car, and the
state of every signalled lane connector around it, frame by frame.

nuPlan records the state of each signalled lane connector (the path through a junction from one
lane to the next) at every lidar sweep, in the log's `traffic_light_status` table (red / green).
Which of those lights is the car's needs the map: nuPlan's HD map (map.gpkg, `lane_connectors`)
gives each connector's centreline, so

- the connectors the car drives through are the ones its recorded path enters at their start and
  follows (within
  `ON_PATH_M`, heading within `ON_PATH_DEG`; the path runs `LOOKAHEAD_S` past the drive's end, so a
  light the car is still waiting at counts);
- the car's light at a frame is the next of those connectors that has a recorded state, from
  `APPROACH_M` before its stop line (the connector's start) until the car is `PAST_M` past it (once
  in the junction the light no longer applies to the car);
- a connector's state is held across gaps of up to `GAP_FRAMES` in the recording when it is the
  same on both sides;
- `command[f]` is that light's state ("red" / "green"), None when no light governs the car.

The result is cached in `conversation_memory/outputs/<drive>/traffic_lights.json`, so a copy of the
outputs folder carries it to computers without the logs or the map. drives.py puts it in the page
drive (`traffic_light_command`, `lights`), session.py tells the answer model the car's light.

    python -m integration.traffic_lights                 # all built drives
    python -m integration.traffic_lights nu_02 --force   # one drive, again
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

import integration.session  # noqa: F401  (puts the project folders on sys.path)

FILE_NAME = "traffic_lights.json"
VERSION = 1
ON_PATH_M = 1.5        # the car's path within this of a connector's centreline ...
ON_PATH_DEG = 35.0     # ... heading the same way, for at least ON_PATH_FRAMES frames: it drives through it
ON_PATH_FRAMES = 5
APPROACH_M = 80.0      # a light governs the car from this far before its stop line
LOOKAHEAD_S = 40.0     # the path past the drive's end, for a light the car is still waiting at
PAST_M = 3.0
GAP_FRAMES = 50
NEAR_M = 120.0         # connectors this close to the car at some frame are drawn
STUB_M = 9.0           # each drawn connector: its first metres from the stop line
STATES = ("red", "green")


def _file(name: str) -> Path:
    from xtalk.runner import scene_dirs

    return scene_dirs(name)[1] / FILE_NAME


def load(name: str) -> dict | None:
    """The cached lights of drive `name`, or None when they were never extracted."""
    try:
        data = json.loads(_file(name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if data.get("version") == VERSION else None


# ------------------------------------------------------------------------------------- reading
def _connectors(gpkg: Path, ids, zone: int, origin) -> dict[int, np.ndarray]:
    """Connector id -> centreline in scene coordinates (UTM minus the drive's origin)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mocks" / "mock-d-data" / "tools"))
    import mapkit
    from gpkg_to_map import gpkg_geometry

    g = sqlite3.connect(f"file:{gpkg.as_posix()}?mode=ro", uri=True)
    out = {}
    try:
        ids = sorted(set(int(i) for i in ids))
        for k in range(0, len(ids), 500):
            chunk = ids[k:k + 500]
            for fid, blob in g.execute(f"SELECT fid, geom FROM lane_connectors WHERE fid IN ({','.join('?' * len(chunk))})", chunk):
                _, parts = gpkg_geometry(blob)
                line = parts[0] if parts else []
                if len(line) < 2:
                    continue
                pts = [mapkit.lonlat_to_utm(x, y, zone) for x, y in line]
                out[int(fid)] = np.array(pts, dtype=float) - np.asarray(origin, dtype=float)
    finally:
        g.close()
    return out


def _stub(line: np.ndarray, length: float) -> np.ndarray:
    """The first `length` metres of a polyline."""
    out, s = [line[0]], 0.0
    for a, b in zip(line[:-1], line[1:]):
        d = float(np.hypot(*(b - a)))
        if s + d >= length:
            out.append(a + (b - a) * ((length - s) / d if d else 0))
            break
        out.append(b)
        s += d
    return np.array(out)


def _follows(path: np.ndarray, heading_deg: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Per path point: on this connector (close to its centreline and heading along it)."""
    a, b = line[:-1], line[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-9)
    ap = path[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(2) / L2[None], 0, 1)
    closest = a[None] + t[..., None] * ab[None]
    dist = np.hypot(*(path[:, None, :] - closest).transpose(2, 0, 1))
    k = dist.argmin(1)
    seg_h = np.degrees(np.arctan2(ab[:, 1], ab[:, 0]))[k]
    dh = np.abs((heading_deg - seg_h + 180) % 360 - 180)
    return (dist[np.arange(len(path)), k] <= ON_PATH_M) & (dh <= ON_PATH_DEG)


def extract(name: str, db_path: Path, gpkg: Path) -> dict:
    """The drive's lights from its nuPlan log and the HD map (see the module notes)."""
    from xtalk import nuplan
    from xtalk.runner import scene_dirs

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mocks" / "mock-d-data" / "tools"))
    import mapkit

    scene = json.loads((scene_dirs(name)[0] / "scene.json").read_text(encoding="utf-8"))
    src = scene["provenance"]["source"]
    n, hp = scene["num_frames"], scene["history_pad"]
    with nuplan.connect(db_path) as db:
        s = nuplan.sweeps(db)
        first = max(int(np.searchsorted(s.t - s.t[0], src["start_s"])), hp + 1)
        origin = s.xy[first - hp - 1]
        if np.hypot(*(origin - np.asarray(src["origin_xy"]))) > 0.05:
            raise ValueError(f"{name}: the log's poses do not line up with the scene (origin differs)")
        tokens = s.tokens[first:first + n]
        index = {t: f for f, t in enumerate(tokens)}
        rows = []
        for k in range(0, len(tokens), 400):
            chunk = tokens[k:k + 400]
            rows += db.execute(
                "SELECT lidar_pc_token, lane_connector_id, status FROM traffic_light_status "
                f"WHERE lidar_pc_token IN ({','.join('?' * len(chunk))})", chunk).fetchall()
        end = min(len(s.t), first + n + int(LOOKAHEAD_S / 0.1))
        path = s.xy[first:end] - origin
        heading = s.heading[first:end]
    state: dict[int, list] = {}
    for tok, cid, st in rows:
        if cid is None or st not in STATES:
            continue
        state.setdefault(int(cid), [None] * n)[index[tok]] = st
    for seq in state.values():  # hold a state across short gaps in the recording
        last = None
        for f, st in enumerate(seq):
            if st is None:
                continue
            if last is not None and 1 < f - last <= GAP_FRAMES and seq[last] == st:
                seq[last + 1:f] = [st] * (f - last - 1)
            last = f
    zone = mapkit.utm_zone(-115.17)  # Las Vegas: UTM zone 11, the zone of the logs' poses
    lines = _connectors(gpkg, state, zone, origin)

    # the car's path: arc length per point, and the connectors it drives through
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    used = []
    for cid, line in lines.items():
        on = _follows(path, heading, line)
        if on.sum() >= ON_PATH_FRAMES:
            idx = np.flatnonzero(on)
            gap = np.hypot(*(path - line[0]).T)
            k = int(gap.argmin())  # the stop line, along our path
            if k and gap[k] > ON_PATH_M:
                continue  # it only joins our path inside the junction: another lane's light
            s0 = arc[k] if k else -float(gap[0])  # behind the drive's start
            used.append((float(s0), float(arc[idx[-1]]), cid))
    used.sort()
    ego_light, stop_m, command = [None] * n, [None] * n, [None] * n
    for f in range(n):
        for s0, s1, cid in used:
            if arc[f] > s0 + PAST_M or s0 - arc[f] > APPROACH_M:
                continue
            ego_light[f], stop_m[f], command[f] = cid, round(s0 - float(arc[f]), 1), state[cid][f]
            break
    # what is drawn: connectors near the car, the first metres from the stop line, state runs
    drawn = []
    for cid, line in lines.items():
        near = np.hypot(*(path[:n, None, :] - line[None, ::3, :]).transpose(2, 0, 1)).min() <= NEAR_M
        if not near and cid not in {c for _, _, c in used}:
            continue
        runs, cur = [], None
        for f, st in enumerate(state[cid]):
            if cur and cur[2] == st and cur[1] == f - 1:
                cur[1] = f
            elif st is not None:
                cur = [f, f, st]
                runs.append(cur)
        stub = _stub(line, STUB_M)
        drawn.append({"id": cid, "p": [round(float(v), 2) for v in stub.ravel()], "runs": runs})
    return {
        "version": VERSION, "drive": name,
        "source": {"log": src.get("log"), "map": f"{gpkg.parent.parent.name}/{gpkg.parent.name}"},
        "notes": "nuPlan's recorded light states per lane connector (traffic_light_status), placed with "
                 "the HD map's connector centrelines; the car's light is the next connector on its "
                 f"recorded path with a state, from {APPROACH_M:.0f} m before the stop line.",
        "command": command, "ego_light": ego_light, "stop_m": stop_m,
        "ego_lights": [{"id": c, "from_m": round(s0, 1), "to_m": round(s1, 1)} for s0, s1, c in used],
        "connectors": drawn,
    }


def build(name: str, nuplan_folder: Path, maps_folder: Path, force: bool = False, log=print) -> dict | None:
    if not force and (have := load(name)) is not None:
        return have
    from integration import setup_drives, setup_map

    if name not in setup_drives.DRIVES or not setup_drives.built(name):
        return None
    db = setup_drives.find_db(nuplan_folder, setup_drives.DRIVES[name][0])
    gpkg = setup_map.find_gpkg(maps_folder)
    if db is None or gpkg is None:
        need = [w for w, have in (("its nuPlan log", db), ("the HD map", gpkg)) if have is None]
        log(f"{name}: traffic lights skipped (needs {' and '.join(need)})")
        return None
    data = extract(name, db, gpkg)
    _file(name).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    known = sum(c is not None for c in data["command"])
    red = sum(c == "red" for c in data["command"])
    log(f"{name}: traffic lights: {len(data['connectors'])} signalled connectors drawn, the car has a light "
        f"on {known / len(data['command']):.0%} of frames ({red / max(known, 1):.0%} of them red)")
    return data


# ------------------------------------------------------------------------------------- for the answers
def light_words(name: str):
    """frame -> a few words on the car's light ("red, stop line 12 m ahead"), or None; None when
    the drive has no light data."""
    data = load(name)
    if data is None:
        return None
    cmd, stop = data["command"], data["stop_m"]

    def words(f: int) -> str | None:
        if not 0 <= f < len(cmd) or cmd[f] is None:
            return None
        d = stop[f]
        where = f"its stop line {d:.0f} m ahead" if d is not None and d > 1 else "the car is at or past its stop line"
        return f"{cmd[f]} ({where})"

    return words


def main(argv=None) -> int:
    from integration import setup_drives, setup_map
    from integration.live_server import DEFAULT_DRIVES

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("drives", nargs="*", default=list(DEFAULT_DRIVES))
    ap.add_argument("--nuplan", help="folder with the nuPlan-mini .db files")
    ap.add_argument("--maps", help="the nuplan-maps-v1.0 folder")
    ap.add_argument("--force", action="store_true", help="extract again even when cached")
    args = ap.parse_args(argv)
    ok = True
    for name in args.drives:
        ok &= build(name, setup_drives.nuplan_dir(args.nuplan), setup_map.maps_dir(args.maps), args.force) is not None
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
