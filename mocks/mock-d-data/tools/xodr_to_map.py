"""Convert an OpenDRIVE (.xodr) road network into a mock D map file (maps/<id>.js).

Works for any OpenDRIVE file with line and arc geometry (all CARLA towns). Writes lane polygons
(driving, shoulder, parking, sidewalk, median, ...), road marks and junction outlines, cropped to
the scenes of drive.js that will be drawn on it, and reports how well those scenes fit the lanes.

CARLA Town06, which the X-CPS study scenes are recorded in:

    curl -LO https://raw.githubusercontent.com/carla-simulator/opendrive-test-files/master/OpenDrive/Town06.xodr
    python mocks/mock-d-data/tools/xodr_to_map.py Town06.xodr --id carla_town06 --name "CARLA Town06" \
        --carla --frames carla_town06 \
        --source "https://github.com/carla-simulator/opendrive-test-files/blob/master/OpenDrive/Town06.xodr" \
        --license-file LICENSE_carla_opendrive_test_files.txt

--carla: CARLA's world y is OpenDRIVE's y negated; the flag writes the map in CARLA's axes, which
is how CARLA scenes are stored. Leave it out for scenes in the file's own OpenDRIVE axes.
"""
import argparse
import math
import pathlib
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mapkit  # noqa: E402

LANE_FILL = {"driving", "shoulder", "parking", "bidirectional", "sidewalk", "biking", "restricted", "median"}


def _f(e, k, d=0.0):
    v = e.get(k)
    return float(v) if v is not None else d


def _cubic(recs, s):
    cur = None
    for r in recs:
        if r[0] <= s + 1e-9:
            cur = r
        else:
            break
    if cur is None:
        return 0.0
    d = s - cur[0]
    return cur[1] + cur[2] * d + cur[3] * d * d + cur[4] * d ** 3


def parse(path):
    roads = []
    for r in ET.parse(path).getroot().findall("road"):
        geos = []
        for g in r.find("planView").findall("geometry"):
            kind = g[0].tag
            if kind not in ("line", "arc"):
                raise ValueError("road %s: %s geometry is not supported yet (line and arc only)" % (r.get("id"), kind))
            geos.append({"s": _f(g, "s"), "x": _f(g, "x"), "y": _f(g, "y"), "hdg": _f(g, "hdg"), "len": _f(g, "length"),
                         "k": _f(g[0], "curvature") if kind == "arc" else 0.0})
        lanes_el = r.find("lanes")
        offsets = [(_f(o, "s"), _f(o, "a"), _f(o, "b"), _f(o, "c"), _f(o, "d")) for o in lanes_el.findall("laneOffset")]
        sections = []
        for sec in lanes_el.findall("laneSection"):
            lanes = []
            for side in ("left", "center", "right"):
                el = sec.find(side)
                for ln in ([] if el is None else el.findall("lane")):
                    lanes.append({
                        "id": int(ln.get("id")), "type": ln.get("type"),
                        "width": [(_f(w, "sOffset"), _f(w, "a"), _f(w, "b"), _f(w, "c"), _f(w, "d")) for w in ln.findall("width")],
                        "marks": [{"s": _f(m, "sOffset"), "type": m.get("type"), "color": m.get("color") or "white", "w": _f(m, "width", 0.15)} for m in ln.findall("roadMark")],
                    })
            sections.append({"s": _f(sec, "s"), "lanes": lanes})
        roads.append({"id": r.get("id"), "len": _f(r, "length"), "junction": r.get("junction"), "geos": geos, "offsets": offsets, "sections": sections})
    return roads


def ref_pose(road, s):
    g = road["geos"][0]
    for c in road["geos"]:
        if c["s"] <= s + 1e-9:
            g = c
    d = min(max(s - g["s"], 0.0), g["len"])
    h, k = g["hdg"], g["k"]
    if abs(k) < 1e-12:
        return g["x"] + d * math.cos(h), g["y"] + d * math.sin(h), h
    return g["x"] + (math.sin(h + k * d) - math.sin(h)) / k, g["y"] - (math.cos(h + k * d) - math.cos(h)) / k, h + k * d


def sample(road, step=1.0):
    """Lane polygons and road marks of one road, in OpenDRIVE axes."""
    lanes_out, marks_out = [], []
    secs = road["sections"]
    for i, sec in enumerate(secs):
        s0 = sec["s"]
        s1 = secs[i + 1]["s"] if i + 1 < len(secs) else road["len"]
        if s1 - s0 < 1e-3:
            continue
        n = max(1, math.ceil((s1 - s0) / step))
        ss = sorted({s0, s1} | {g["s"] for g in road["geos"] if s0 < g["s"] < s1} | {s0 + (s1 - s0) * j / n for j in range(n + 1)})
        poses = [ref_pose(road, s) for s in ss]
        offs = [_cubic(road["offsets"], s) for s in ss]
        by_id = {l["id"]: l for l in sec["lanes"]}

        def bounds(lane_id, j):
            t = offs[j]
            if lane_id == 0:
                return t, t
            sign = 1 if lane_id > 0 else -1
            inner = t
            for k in range(1, abs(lane_id) + 1):
                inner = t
                t += sign * _cubic(by_id[sign * k]["width"], ss[j] - s0)
            return inner, t

        def at(j, t):
            x, y, h = poses[j]
            return x - t * math.sin(h), y + t * math.cos(h)

        junction = road["junction"] not in (None, "-1")
        for ln in sec["lanes"]:
            tt = [bounds(ln["id"], j) for j in range(len(ss))]
            if ln["id"] != 0 and ln["type"] in LANE_FILL:
                inner = [at(j, tt[j][0]) for j in range(len(ss))]
                outer = [at(j, tt[j][1]) for j in range(len(ss))]
                lanes_out.append({"type": ln["type"], "junction": junction, "road": road["junction"] if junction else None, "pts": inner + outer[::-1]})
            ms = ln["marks"]
            for k, m in enumerate(ms):
                if m["type"] in (None, "none"):
                    continue
                a = s0 + m["s"]
                b = s0 + ms[k + 1]["s"] if k + 1 < len(ms) else s1
                idx = [j for j, s in enumerate(ss) if a - 1e-6 <= s <= b + 1e-6]
                if len(idx) >= 2:
                    marks_out.append({"type": m["type"], "color": m["color"], "w": m["w"], "junction": junction, "pts": [at(j, tt[j][1]) for j in idx]})
    return lanes_out, marks_out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xodr")
    ap.add_argument("--id", required=True, help="map id; scenes name it in `map`")
    ap.add_argument("--name", help="display name")
    ap.add_argument("--carla", action="store_true", help="write CARLA world axes (y = -OpenDRIVE y)")
    ap.add_argument("--frames", nargs="*", default=[], help="scene coordinate_frame values drawn on this map")
    ap.add_argument("--scenes", nargs="*", default=[], help="scene ids drawn on this map (besides --frames and scenes naming it)")
    ap.add_argument("--source", default="", help="where the file came from (shown in the page)")
    ap.add_argument("--license", default="", help="one-line licence (shown in the page)")
    ap.add_argument("--note", action="append", default=[], help="a caveat shown in the page's map info (repeatable)")
    ap.add_argument("--license-file", help="full licence text to copy into the file header")
    ap.add_argument("--margin", type=float, nargs=2, default=(160.0, 110.0), metavar=("X", "Y"), help="metres kept around the drive")
    ap.add_argument("--no-crop", action="store_true", help="keep the whole network")
    ap.add_argument("--drive", help="drive.js to crop to and check against (default: ../drive.js)")
    args = ap.parse_args()

    drive = mapkit.load_drive(args.drive)
    bound = mapkit.scenes_for(drive, args.id, args.frames, args.scenes)
    box = None
    if not args.no_crop:
        if not bound:
            sys.exit("no scene in drive.js is drawn on map %r; pass --frames/--scenes, give a scene `map`, or use --no-crop" % args.id)
        box = mapkit.crop_box(mapkit.drive_points(drive, bound), *args.margin)

    fy = -1 if args.carla else 1
    lanes, marks, junctions = [], [], {}
    for road in parse(args.xodr):
        ls, ms = sample(road)
        for l in ls:
            p = [(x, fy * y) for x, y in l["pts"]]
            if box and not mapkit.touches(box, p):
                continue
            lanes.append({"t": l["type"], "j": 1 if l["junction"] else 0, "p": mapkit.flat(mapkit.simplify(p))})
            if l["junction"] and l["type"] == "driving":
                junctions.setdefault(l["road"], []).extend(p)
        for m in ms:
            p = [(x, fy * y) for x, y in m["pts"]]
            if box and not mapkit.touches(box, p):
                continue
            marks.append({"t": m["type"], "c": m["color"], "w": round(m["w"], 2), "j": 1 if m["junction"] else 0, "p": mapkit.flat(mapkit.simplify(p))})

    allp = [pt for l in lanes for pt in mapkit.pairs(l["p"])]
    m = {
        "id": args.id, "name": args.name or args.id, "source": args.source, "license": args.license,
        "generator": "xodr_to_map.py", "axes": "CARLA world (OpenDRIVE y negated)" if args.carla else "OpenDRIVE",
        "frames": args.frames, "scenes": args.scenes, "notes": args.note,
        "bbox": [round(min(x for x, _ in allp)), round(min(y for _, y in allp)), round(max(x for x, _ in allp)), round(max(y for _, y in allp))],
        "lanes": lanes, "marks": marks, "areas": [],
        "junctions": [{"id": jid, "hull": mapkit.flat(mapkit.hull(p))} for jid, p in junctions.items()],
    }
    lic = pathlib.Path(args.license_file).read_text(encoding="utf-8") if args.license_file else args.license
    mapkit.write_map(m, "Source: %s\n\n%s" % (args.source or args.xodr, lic or "(no licence given)"))
    mapkit.fit_report(m, drive, bound)


if __name__ == "__main__":
    main()
