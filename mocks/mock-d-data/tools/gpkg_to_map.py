"""Convert a GeoPackage map (nuPlan's map.gpkg, or any other) into a mock D map file (maps/<id>.js).

nuPlan ships one GeoPackage per city (nuplan-maps-v1.0/<location>/<version>/map.gpkg). Its geometry
is stored in longitude/latitude (EPSG:4326); layers in lon/lat are projected here to UTM metres
(--utm-zone, default: the zone of the map's centre), the axes nuPlan's logs use. Its scenes, as written by conversation_memory/src/xtalk/nuplan.py, are in a "local"
frame: map coordinates minus an origin (no rotation). Link such a scene to the map in drive.js
with  "map": {"id": "<map id>", "offset": [origin_x, origin_y]}  and the page draws the map under
it. Every polygon layer becomes lanes or areas and every line layer road marks, using LAYERS
below (nuPlan's layer names) or --layer overrides; --list shows the layers a file has.

    python mocks/mock-d-data/tools/gpkg_to_map.py map.gpkg --list
    python mocks/mock-d-data/tools/gpkg_to_map.py map.gpkg --id nuplan_las_vegas --name "nuPlan Las Vegas" \
        --source "nuPlan maps v1.0, us-nv-las-vegas-strip" --license "nuPlan dataset terms (non-commercial)"

The crop comes from the drive.js scenes that use the map (through their offset), or from
--center X Y --radius R / --bbox X0 Y0 X1 Y1 in map coordinates. Standard library only.
"""
import argparse
import pathlib
import sqlite3
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mapkit  # noqa: E402

# layer -> (kind, type, in a junction). kind: lane (drivable, drawn as road), area (crosswalk,
# walkway, carpark, stop_line, ...), mark (a line). Names as in nuPlan's map.gpkg.
LAYERS = {
    "lanes_polygons": ("lane", "driving", 0),
    "generic_drivable_areas": ("lane", "driving", 0),
    "intersections": ("lane", "driving", 1),
    "carpark_areas": ("area", "carpark", 0),
    "walkways": ("area", "walkway", 0),
    "crosswalks": ("area", "crosswalk", 0),
    "stop_polygons": ("area", "stop_line", 0),
    "boundaries": ("mark", "solid", 0),
}


# ------------------------------------------------------------------ GeoPackage geometry
def _envelope_size(flags):
    return {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get((flags >> 1) & 0x07, 0)


def gpkg_geometry(blob):
    """(envelope or None, list of parts); each part is a list of (x, y) rings/lines."""
    if blob is None or blob[:2] != b"GP":
        raise ValueError("not a GeoPackage geometry")
    flags = blob[3]
    end = "<" if flags & 1 else ">"
    esize = _envelope_size(flags)
    env = struct.unpack(end + "4d", blob[8:40]) if esize else None  # minx, maxx, miny, maxy
    parts, _ = _wkb(blob, 8 + esize)
    return env, parts


def _wkb(b, o):
    end = "<" if b[o] == 1 else ">"
    (t,) = struct.unpack_from(end + "I", b, o + 1)
    o += 5
    dims = 2
    if t & 0x80000000:
        dims += 1
    if t & 0x40000000:
        dims += 1
    t &= 0x0FFFFFFF
    if t > 1000:
        dims = {1: 3, 2: 3, 3: 4}[t // 1000]
        t %= 1000

    def points(o):
        (n,) = struct.unpack_from(end + "I", b, o)
        o += 4
        pts = []
        for _ in range(n):
            xy = struct.unpack_from(end + "%dd" % dims, b, o)
            pts.append((xy[0], xy[1]))
            o += 8 * dims
        return pts, o

    if t == 1:  # point
        xy = struct.unpack_from(end + "%dd" % dims, b, o)
        return [[(xy[0], xy[1])]], o + 8 * dims
    if t == 2:  # line string
        pts, o = points(o)
        return [pts], o
    if t == 3:  # polygon: exterior ring only (holes are not drawn)
        (nr,) = struct.unpack_from(end + "I", b, o)
        o += 4
        rings = []
        for _ in range(nr):
            pts, o = points(o)
            rings.append(pts)
        return rings[:1], o
    if t in (4, 5, 6, 7):  # multi* and collections
        (n,) = struct.unpack_from(end + "I", b, o)
        o += 4
        out = []
        for _ in range(n):
            parts, o = _wkb(b, o)
            out += parts
        return out, o
    raise ValueError("WKB type %d not supported" % t)


def layers(db):
    return db.execute("SELECT table_name, column_name, geometry_type_name FROM gpkg_geometry_columns").fetchall()


def layer_srs(db):
    """table -> srs_id (4326: lon/lat degrees)."""
    return dict(db.execute("SELECT table_name, srs_id FROM gpkg_geometry_columns").fetchall())


def is_lonlat(db, srs_id):
    row = db.execute("SELECT organization, organization_coordsys_id FROM gpkg_spatial_ref_sys WHERE srs_id = ?",
                     (srs_id,)).fetchone()
    return srs_id in (4326, 4979) or (row is not None and str(row[0]).upper() == "EPSG" and row[1] in (4326, 4979))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpkg")
    ap.add_argument("--list", action="store_true", help="list the file's layers and exit")
    ap.add_argument("--id", help="map id; scenes name it in `map`")
    ap.add_argument("--name")
    ap.add_argument("--frames", nargs="*", default=[], help="scene coordinate_frame values drawn on this map with no offset")
    ap.add_argument("--scenes", nargs="*", default=[], help="scene ids drawn on this map with no offset")
    ap.add_argument("--layer", action="append", default=[], metavar="NAME=KIND:TYPE[:J]",
                    help="add or change a layer mapping, e.g. lane_connectors=lane:driving:1 or baseline_paths=mark:broken; KIND 'skip' drops one")
    ap.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"))
    ap.add_argument("--radius", type=float, default=250.0)
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--margin", type=float, nargs=2, default=(160.0, 160.0), metavar=("X", "Y"))
    ap.add_argument("--source", default="")
    ap.add_argument("--license", default="")
    ap.add_argument("--note", action="append", default=[], help="a caveat shown in the page's map info (repeatable)")
    ap.add_argument("--license-file")
    ap.add_argument("--drive")
    ap.add_argument("--utm-zone", type=int, help="UTM zone for layers stored in lon/lat (default: from the map's centre)")
    args = ap.parse_args()

    db = sqlite3.connect("file:%s?mode=ro" % pathlib.Path(args.gpkg).resolve().as_posix(), uri=True)
    present = layers(db)
    srs = layer_srs(db)
    lonlat = {t for t in srs if is_lonlat(db, srs[t])}
    zone = args.utm_zone
    if lonlat and zone is None:
        ext = db.execute("SELECT AVG((min_x + max_x) / 2) FROM gpkg_contents WHERE min_x IS NOT NULL AND table_name IN (%s)"
                         % ",".join("'%s'" % t for t in lonlat)).fetchone()[0]
        zone = mapkit.utm_zone(ext) if ext is not None else 11
    if lonlat and not args.list:
        print("layers in lon/lat projected to UTM zone %dN (EPSG:326%02d)" % (zone, zone))
    if args.list:
        for t, c, g in present:
            (n,) = db.execute('SELECT COUNT(*) FROM "%s"' % t).fetchone()
            print("%-28s %-16s %7d rows   -> %s" % (t, g, n, LAYERS.get(t, "not used (add with --layer)")))
        return
    if not args.id:
        sys.exit("--id is required")
    table = dict(LAYERS)
    for spec in args.layer:
        name, _, rhs = spec.partition("=")
        bits = rhs.split(":")
        table[name] = None if bits[0] == "skip" else (bits[0], bits[1] if len(bits) > 1 else "driving", int(bits[2]) if len(bits) > 2 else 0)

    drive = mapkit.load_drive(args.drive)
    bound = mapkit.scenes_for(drive, args.id, args.frames, args.scenes)
    if args.bbox:
        box = tuple(args.bbox)
    elif args.center:
        (cx, cy), r = args.center, args.radius
        box = (cx - r, cy - r, cx + r, cy + r)
    elif bound:
        box = mapkit.crop_box(mapkit.drive_points(drive, bound), *args.margin)
    else:
        sys.exit("say where to crop: --center/--bbox, or link a drive.js scene to map %r with its offset" % args.id)
    x0, y0, x1, y1 = box

    lanes, marks, areas, used = [], [], [], []
    for t, col, _ in present:
        rule = table.get(t)
        if not rule:
            continue
        kind, typ, j = rule
        used.append(t)
        project = t in lonlat
        for (blob,) in db.execute('SELECT "%s" FROM "%s"' % (col, t)):
            env, parts = gpkg_geometry(blob)
            if project:
                if env:  # envelope corners -> UTM (the area is small, so the corners bound it)
                    cs = [mapkit.lonlat_to_utm(x, y, zone) for x in env[:2] for y in env[2:]]
                    env = (min(c[0] for c in cs), max(c[0] for c in cs), min(c[1] for c in cs), max(c[1] for c in cs))
                    if env[1] < x0 or env[0] > x1 or env[3] < y0 or env[2] > y1:
                        continue
                parts = [[mapkit.lonlat_to_utm(x, y, zone) for x, y in p] for p in parts]
            elif env and (env[1] < x0 or env[0] > x1 or env[3] < y0 or env[2] > y1):
                continue
            for p in parts:
                if len(p) < 2 or not mapkit.touches(box, p):
                    continue
                flatp = mapkit.flat(mapkit.simplify(p))
                if kind == "lane":
                    lanes.append({"t": typ, "j": j, "p": flatp})
                elif kind == "area":
                    areas.append({"t": typ, "p": flatp})
                else:
                    marks.append({"t": typ, "c": "white", "w": 0.12, "j": 0, "p": flatp})
    print("layers used:", ", ".join(used) or "none (see --list)")
    junctions = [{"id": "j%d" % i, "hull": mapkit.flat(mapkit.hull(mapkit.pairs(l["p"])))} for i, l in enumerate(lanes) if l["j"]]
    m = {
        "id": args.id, "name": args.name or args.id, "source": args.source, "license": args.license,
        "generator": "gpkg_to_map.py", "axes": ("UTM zone %dN metres (projected from lon/lat)" % zone) if lonlat else "GeoPackage (as stored)",
        "frames": args.frames, "scenes": args.scenes, "notes": args.note, "bbox": [round(v) for v in box],
        "lanes": lanes, "marks": marks, "areas": areas, "junctions": junctions,
    }
    lic = pathlib.Path(args.license_file).read_text(encoding="utf-8") if args.license_file else args.license
    mapkit.write_map(m, "Source: %s\n\n%s" % (args.source or args.gpkg, lic or "(no licence given)"))
    mapkit.fit_report(m, drive, bound)


if __name__ == "__main__":
    main()
