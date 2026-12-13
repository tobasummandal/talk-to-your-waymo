"""The real road map under mock D's nuPlan drives: nuPlan's HD map of Las Vegas, cropped to the drives.

nuPlan's logs give positions in UTM zone 11N (EPSG:32611, the `epsg` of every ego pose), and each
converted drive keeps the map position of its (0, 0) in `provenance.source.origin_xy`, so a drive is
drawn on the map with `"map": {"id": MAP_ID, "offset": origin_xy}` (drives.py adds it). The map
itself, `nuplan-maps-v1.0/us-nv-las-vegas-strip/<version>/map.gpkg`, stores lon/lat;
mocks/mock-d-data/tools/gpkg_to_map.py projects it to the same UTM metres and writes
mocks/mock-d-data/maps/nuplan_las_vegas.js (lanes, intersections, crosswalks, walkways, stop lines,
car parks, lane boundaries), cropped to the area the built drives cover, then reports how much of each
drive's tracks lies off the mapped road.

    python -m integration.setup_map                                   # map from ~/Downloads/nuplan-maps-v1.0
    python -m integration.setup_map --maps D:/nuplan/nuplan-maps-v1.0

The map file is derived from nuPlan data (non-commercial dataset terms), like the drives, so it is
git-ignored and built on each machine (python start.py does it when the maps are there).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import integration.session  # noqa: F401  (puts the project folders on sys.path)

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "mocks" / "mock-d-data" / "tools"
MAP_FILE = ROOT / "mocks" / "mock-d-data" / "maps" / "nuplan_las_vegas.js"
MAP_ID = "nuplan_las_vegas"
LOCATION = "us-nv-las-vegas-strip"
DEFAULT_MAPS = Path.home() / "Downloads" / "nuplan-maps-v1.0"
MARGIN_M = 120.0


def maps_dir(given: str | None = None) -> Path:
    return Path(given or os.environ.get("NUPLAN_MAPS_DIR") or DEFAULT_MAPS).expanduser()


def find_gpkg(folder: Path) -> Path | None:
    """The newest Las Vegas map.gpkg under `folder` (maps/<location>/<version>/map.gpkg)."""
    found = sorted(folder.rglob(f"{LOCATION}/*/map.gpkg")) if folder.is_dir() else []
    return found[-1] if found else None


def origin(name: str) -> list[float] | None:
    """The map position of drive `name`'s (0, 0), if it is a Las Vegas nuPlan drive."""
    from xtalk.runner import scene_dirs

    scene_dir, _ = scene_dirs(name)
    try:
        scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    src = scene.get("provenance", {}).get("source", {})
    xy = src.get("origin_xy")
    if not xy or src.get("dataset") != "nuplan" or src.get("location") != "las_vegas":
        return None
    return [float(xy[0]), float(xy[1])]


def map_link(name: str) -> dict | None:
    """drives.py's `map` entry for drive `name`, when the map file exists and the drive is on it."""
    xy = origin(name)
    return {"id": MAP_ID, "offset": xy} if xy and MAP_FILE.is_file() else None


def build(drives, folder: Path, log=print) -> bool:
    from integration import drives as drv
    from integration import setup_drives

    gpkg = find_gpkg(folder)
    if gpkg is None:
        log(f"No {LOCATION} map.gpkg under {folder}; drives keep the illustrative road.")
        return False
    linked = {}
    for name in drives:
        xy = origin(name) if setup_drives.built(name) else None
        if xy is None:
            continue
        d = drv.page_drive(name)
        linked[name] = {"ego": d["ego"], "agents": [{"id": a["id"], "track": a["track"]} for a in d["agents"]],
                        "map": {"id": MAP_ID, "offset": xy}}
    if not linked:
        log("No built Las Vegas drive to put on the map.")
        return False
    xs = [r[0] + s["map"]["offset"][0] for s in linked.values() for r in s["ego"]]
    ys = [r[1] + s["map"]["offset"][1] for s in linked.values() for r in s["ego"]]
    box = [min(xs) - MARGIN_M, min(ys) - MARGIN_M, max(xs) + MARGIN_M, max(ys) + MARGIN_M]
    # the converter reads drive.js's format for its fit report: the drives, linked to the map
    tmp = MAP_FILE.parent.parent / "tools" / ".nuplan_drives_for_fit.js"
    tmp.write_text("window.MOCKD_DATA.drive = " + json.dumps({"scenes": linked}) + ";", encoding="utf-8")
    try:
        cmd = [sys.executable, str(TOOLS / "gpkg_to_map.py"), str(gpkg), "--id", MAP_ID,
               "--name", "nuPlan Las Vegas Strip", "--bbox", *map(str, box), "--drive", str(tmp),
               "--source", f"nuPlan maps v1.0, {LOCATION} ({gpkg.parent.name})",
               "--license", "nuPlan dataset terms (non-commercial use only; see nuplan.org)",
               "--note", "nuPlan's HD map, cropped to the drives; lanes, intersections, crosswalks, "
                         "walkways, stop lines and lane boundaries as mapped (EPSG:4326 projected to UTM 11N)."]
        log(f"Converting {gpkg} ...")
        run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        for line in run.stdout.splitlines():  # the per-road-user fit lines are replaced by fit() below
            if "off the road:" not in line:
                log("  " + line)
        if run.returncode:
            log(run.stderr)
    finally:
        tmp.unlink(missing_ok=True)
    if run.returncode or not MAP_FILE.is_file():
        return False
    for line in fit(linked):
        log("  " + line)
    return True


def fit(linked: dict) -> list[str]:
    """Per drive: the share of the car's, other vehicles' and pedestrians' positions on mapped lanes
    (pedestrians also on walkways, crosswalks and car parks). The car at 100% means the drive and
    the map line up."""
    sys.path.insert(0, str(TOOLS))
    import mapkit

    from xtalk.runner import scene_dirs

    txt = MAP_FILE.read_text(encoding="utf-8")
    m = json.loads(txt[txt.index(".push(") + 6: txt.rindex(");")])

    def polys(items, types):
        out = []
        for o in items:
            if o["t"] in types:
                pp = mapkit.pairs(o["p"])
                out.append((min(x for x, _ in pp), min(y for _, y in pp), max(x for x, _ in pp), max(y for _, y in pp), pp))
        return out

    road = polys(m["lanes"], {"driving"})
    side = polys(m["areas"], {"walkway", "carpark", "crosswalk"})

    def inside(P, x, y):
        return any(a <= x <= c and b <= y <= d and mapkit.in_poly(pp, x, y) for a, b, c, d, pp in P)

    lines = []
    for name, s in linked.items():
        ox, oy = s["map"]["offset"]
        types = {a["id"]: a["type"] for a in json.loads(
            (scene_dirs(name)[0] / "scene.json").read_text(encoding="utf-8"))["agents"]}
        ego = [(r[0] + ox, r[1] + oy) for r in s["ego"]][::10]
        count = {"vehicle": [0, 0], "pedestrian": [0, 0]}
        for a in s["agents"]:
            kind = types.get(a["id"], "vehicle")
            for r in [r for r in a["track"] if r][::10]:
                x, y = r[0] + ox, r[1] + oy
                count[kind][0] += 1
                count[kind][1] += inside(road, x, y) if kind == "vehicle" else inside(road, x, y) or inside(side, x, y)
        pct = lambda c: f"{c[1] / c[0]:.0%}" if c[0] else "-"  # noqa: E731
        lines.append(f"{name}: car on mapped lanes {sum(inside(road, x, y) for x, y in ego) / len(ego):.0%}, "
                     f"other vehicles {pct(count['vehicle'])}, pedestrians on lanes/walkways/crosswalks "
                     f"{pct(count['pedestrian'])}")
    return lines


def main(argv=None) -> int:
    from integration.live_server import DEFAULT_DRIVES

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maps", help=f"the nuplan-maps-v1.0 folder (default {DEFAULT_MAPS})")
    ap.add_argument("--drives", nargs="+", default=list(DEFAULT_DRIVES))
    args = ap.parse_args(argv)
    return 0 if build(args.drives, maps_dir(args.maps)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
