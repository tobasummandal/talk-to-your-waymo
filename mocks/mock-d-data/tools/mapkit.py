"""Shared helpers for the mock D map converters (standard library only).

A map file is a plain script that registers one map with the page:

    window.MOCKD_DATA.maps.push({ id, name, source, license, frames, scenes, bbox,
                                  lanes, marks, areas, junctions })

All coordinates are flat [x, y, x, y, ...] lists in the map's own axes. See ../README.md
("Map format") for every field. The converters build the dict; this module crops, simplifies,
checks the fit against drive.js and writes the file, then lists it in ../maps/index.js.
"""
import json
import math
import pathlib
import re

DATA = pathlib.Path(__file__).resolve().parent.parent  # mocks/mock-d-data
MAPS = DATA / "maps"


# ------------------------------------------------------------------ geometry
def simplify(pts, tol=0.03):
    """Ramer-Douglas-Peucker on a list of (x, y). A closed ring (first point == last) is split at
    its farthest point first, since RDP measures from the first-to-last segment."""
    pts = list(pts)
    if len(pts) >= 4 and pts[0] == pts[-1]:
        ring = pts[:-1]
        far = max(range(len(ring)), key=lambda i: (ring[i][0] - ring[0][0]) ** 2 + (ring[i][1] - ring[0][1]) ** 2)
        if far == 0:
            return pts
        return simplify(ring[: far + 1], tol)[:-1] + simplify(ring[far:] + [ring[0]], tol)
    if len(pts) < 3:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        (x1, y1), (x2, y2) = pts[a], pts[b]
        L = math.hypot(x2 - x1, y2 - y1) or 1e-9
        best, bi = -1.0, -1
        for i in range(a + 1, b):
            d = abs((x2 - x1) * (y1 - pts[i][1]) - (x1 - pts[i][0]) * (y2 - y1)) / L
            if d > best:
                best, bi = d, i
        if best > tol:
            keep[bi] = True
            stack += [(a, bi), (bi, b)]
    return [p for p, k in zip(pts, keep) if k]


def hull(pts):
    """Convex hull (monotone chain)."""
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def flat(pts, nd=2):
    return [round(v, nd) for p in pts for v in p]


def pairs(p):
    return [(p[i], p[i + 1]) for i in range(0, len(p), 2)]


def in_poly(pp, x, y):
    inside = False
    for i in range(len(pp)):
        (xa, ya), (xb, yb) = pp[i], pp[i - 1]
        if (ya > y) != (yb > y) and x < (xb - xa) * (y - ya) / (yb - ya) + xa:
            inside = not inside
    return inside


# ------------------------------------------------------------------ projection (lon/lat -> UTM)
def utm_zone(lon):
    return int((lon + 180) // 6) + 1


def lonlat_to_utm(lon, lat, zone):
    """WGS84 longitude/latitude (degrees) -> UTM easting, northing (metres) in `zone`, northern
    hemisphere (EPSG:326zz). Snyder's series; sub-millimetre within a zone. nuPlan's map.gpkg stores
    its geometry in lon/lat (EPSG:4326) while its logs, and so the converted scenes, are in UTM."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    phi, lam = math.radians(lat), math.radians(lon)
    lam0 = math.radians((zone - 1) * 6 - 180 + 3)
    n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    t, c = math.tan(phi) ** 2, ep2 * math.cos(phi) ** 2
    A = math.cos(phi) * (lam - lam0)
    M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * phi)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * phi)
             - (35 * e2 ** 3 / 3072) * math.sin(6 * phi))
    x = k0 * n * (A + (1 - t + c) * A ** 3 / 6 + (5 - 18 * t + t * t + 72 * c - 58 * ep2) * A ** 5 / 120) + 500000.0
    y = k0 * (M + n * math.tan(phi) * (A * A / 2 + (5 - t + 9 * c + 4 * c * c) * A ** 4 / 24
                                       + (61 - 58 * t + t * t + 600 * c - 330 * ep2) * A ** 6 / 720))
    return x, y


# ------------------------------------------------------------------ transforms (map -> scene)
def affine(spec):
    """[a, b, c, d, e, f] with scene = (a*x + c*y + e, b*x + d*y + f), from a scene's `map` entry."""
    if not spec:
        return [1, 0, 0, 1, 0, 0]
    if spec.get("transform"):
        return list(spec["transform"])
    if spec.get("offset"):
        ox, oy = spec["offset"]
        return [1, 0, 0, 1, -ox, -oy]
    return [1, 0, 0, 1, 0, 0]


def inverse(T):
    a, b, c, d, e, f = T
    det = a * d - b * c
    return [d / det, -b / det, -c / det, a / det, (c * f - d * e) / det, (b * e - a * f) / det]


def apply(T, x, y):
    return T[0] * x + T[2] * y + T[4], T[1] * x + T[3] * y + T[5]


# ------------------------------------------------------------------ drive.js
def load_drive(path=None):
    txt = pathlib.Path(path or DATA / "drive.js").read_text(encoding="utf-8")
    start = txt.index("window.MOCKD_DATA.drive = ") + len("window.MOCKD_DATA.drive = ")
    return json.loads(txt[start: txt.rstrip().rindex(";")])


def scenes_for(drive, map_id, frames, scene_ids):
    """Scenes this map is drawn under, with each one's map -> scene transform (as the page decides)."""
    out = {}
    for sid, sc in drive["scenes"].items():
        ref = sc.get("map")
        if isinstance(ref, str):
            ref = {"id": ref}
        if ref:
            if ref.get("id") == map_id:
                out[sid] = affine(ref)
        elif sid in scene_ids or sc.get("coordinate_frame") in frames:
            out[sid] = affine(None)
    return out


def drive_points(drive, bound):
    """Every recorded position of the bound scenes, in map coordinates."""
    pts = []
    for sid, T in bound.items():
        Ti = inverse(T)
        sc = drive["scenes"][sid]
        for rows in [sc["ego"]] + [a["track"] for a in sc["agents"]]:
            pts += [apply(Ti, r[0], r[1]) for r in rows if r]
    return pts


def crop_box(pts, margin_x, margin_y):
    return (min(p[0] for p in pts) - margin_x, min(p[1] for p in pts) - margin_y,
            max(p[0] for p in pts) + margin_x, max(p[1] for p in pts) + margin_y)


def touches(box, pts):
    x0, y0, x1, y1 = box
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in pts)


# ------------------------------------------------------------------ report + write
def fit_report(m, drive, bound):
    """Print, per scene, the share of each road user's samples that are off the drivable lanes."""
    polys = []
    for l in m["lanes"]:
        if l["t"] in ("driving", "shoulder", "parking", "bidirectional"):
            pp = pairs(l["p"])
            polys.append((min(x for x, _ in pp), min(y for _, y in pp), max(x for x, _ in pp), max(y for _, y in pp), pp))

    def on_road(x, y):
        return any(a <= x <= c and b <= y <= d and in_poly(pp, x, y) for a, b, c, d, pp in polys)

    if not bound:
        print("no scene in drive.js is drawn on this map (give a scene `map: {id: '%s'}` or pass --frames/--scenes)" % m["id"])
    for sid, T in bound.items():
        Ti = inverse(T)
        sc = drive["scenes"][sid]
        off = []
        for rows, name in [(sc["ego"], "ego")] + [(a["track"], "agent %s" % a["id"]) for a in sc["agents"]]:
            rr = [apply(Ti, r[0], r[1]) for r in rows if r][::5]
            bad = sum(not on_road(x, y) for x, y in rr)
            if bad:
                off.append("%s %d%%" % (name, round(100 * bad / len(rr))))
        print("  %-18s off the road: %s" % (sid, ", ".join(off) or "none"))


def write_map(m, notice, out_name=None):
    """Write maps/<id>.js and list it in maps/index.js. `notice` is the source and licence text."""
    MAPS.mkdir(exist_ok=True)
    name = out_name or (re.sub(r"[^A-Za-z0-9_.-]", "_", m["id"]) + ".js")
    body = "\n".join(" * " + line if line else " *" for line in notice.strip().splitlines())
    text = ("/* Mock D map '%s', generated by tools/%s; do not edit by hand.\n *\n%s\n */\n"
            "window.MOCKD_DATA = window.MOCKD_DATA || {};\n"
            "(window.MOCKD_DATA.maps = window.MOCKD_DATA.maps || []).push(%s);\n") % (
        m["id"], m.get("generator", "?"), body, json.dumps(m, separators=(",", ":")))
    path = MAPS / name
    path.write_text(text, encoding="utf-8", newline="\n")
    register(name)
    print("wrote %s (%d KB): %d lanes, %d marks, %d areas, %d junctions" % (
        path, round(path.stat().st_size / 1024), len(m["lanes"]), len(m["marks"]), len(m.get("areas", [])), len(m.get("junctions", []))))
    return path


def register(name):
    """Add a map file to maps/index.js (the list the page loads)."""
    idx = MAPS / "index.js"
    txt = idx.read_text(encoding="utf-8")
    files = json.loads(re.search(r"MAP_FILES = (\[.*?\]);", txt, re.S).group(1))
    if name not in files:
        files.append(name)
        txt = re.sub(r"MAP_FILES = \[.*?\];", "MAP_FILES = " + json.dumps(files) + ";", txt, flags=re.S)
        idx.write_text(txt, encoding="utf-8", newline="\n")
        print("listed %s in %s" % (name, idx))
