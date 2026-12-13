# Mock D data

`../mock-d-dashboard.html` holds no data of its own. It loads plain scripts from this folder with
`<script src>`, which works from `file://` without a server. Keep this folder next to the page.

The page runs in three ways:

| How it is opened | What it shows |
|---|---|
| from `file://` | the scripted drive (`../README.md`, "The scripted drive"), with its emotion from an offline stand-in (labelled as such) |
| served by `integration/emotion_server.py` (`python -m integration.emotion_server`, then http://127.0.0.1:8765/) | the scripted drive, with the team's real emotion estimate; see `integration/README.md`, "The emotion server" |
| served by `python start.py` | everything real; see "Live mode" below |

| File | What it holds | Real or fake |
|---|---|---|
| `drive.js` | `window.MOCKD_DATA.drive`: the six-scene drive (tracks, light commands, detector scores, planner output) | real X-CPS study scenes, except `synthetic_cut_in` |
| `fake-backend.js` | `window.MOCKD_DATA.fake`: everything scripted or invented for the demo | fake |
| `live-backend.js` | in live mode only (below): replaces every key of `fake` with values from the live drive and backend | real |
| `maps/index.js` | the list of map files to load (`MAP_FILES`) | - |
| `maps/carla_town06.js` | CARLA Town06 lanes, shoulders, lane lines, curbs and junction outlines around the drive | real map (MIT, CVC/UAB), generated |
| `maps/nuplan_las_vegas.js` | nuPlan's HD map of the Las Vegas Strip, cropped to the four nuPlan drives (git-ignored; in the data zip of SETUP.md, or built by `integration/setup_map.py`) | real map (nuPlan dataset terms, non-commercial), generated |
| `tools/xodr_to_map.py` | OpenDRIVE (`.xodr`, e.g. any CARLA town) to a map file | tool |
| `tools/gpkg_to_map.py` | GeoPackage (`.gpkg`, e.g. nuPlan's `map.gpkg`) to a map file | tool |
| `tools/mapkit.py` | shared by the two converters: crop, simplify, fit report, write and list the file | tool |

## Live mode (`python start.py`)

Served by `integration/live_server.py`, the page loads its drive from `/api/drive.js?drive=nu_0X`
(conversation_memory's nuPlan drives, with events and suggested questions found by
`integration/drives.py`) instead of `drive.js`, and `live-backend.js` replaces every key of
`fake-backend.js` with real values: answers come from `/api/ask`, re-styled answers from
`/api/restyle`. From `file://`, or behind the plain emotion server, the page is the scripted mock as
before. See `integration/README.md`, "Live mock D".

On nuPlan drives with recorded lights (`lights` in the drive: each signalled connector's first metres
from its stop line, `runs` of [first frame, last frame, state], and per frame the car's own light,
`ego_light`, and metres to its stop line, `stop_m`), the road view colours every connector by its
state at that frame and puts the signal head at the car's own stop line, instead of guessing it from
the junctions. `?t=<seconds>` in the URL starts the drive there.

## Maps

### Which map a scene is drawn on

For each scene the page takes the first of:

1. the map the scene names: `"map": {"id": "<map id>"}` in `drive.js`, optionally with how map
   coordinates become scene coordinates:
   - `"offset": [x, y]`: scene = map - offset (a `local` frame cut from a bigger map, as
     `conversation_memory/src/xtalk/nuplan.py` writes: map coordinates minus the origin, no rotation);
   - `"transform": [a, b, c, d, e, f]`: scene = (a x + c y + e, b x + d y + f), for a rotation or a
     mirror as well;
2. a map whose `scenes` lists the scene id, or whose `frames` lists its `coordinate_frame`
   (`carla_town06` for the X-CPS study scenes);
3. otherwise, or when the scene starts outside the map's cropped area, a plain straight road
   (illustrative).

The "about" link under the road view says which rule applied and why.

### Adding a map

Every converter writes `maps/<id>.js`, adds it to `maps/index.js`, and prints how much of each
linked scene is off the road (a quick check that the coordinates line up). Both crop to the area
around the scenes that use the map; standard-library Python only.

**OpenDRIVE** (CARLA towns, RoadRunner exports). Town06 was made with:

```
curl -LO https://raw.githubusercontent.com/carla-simulator/opendrive-test-files/master/OpenDrive/Town06.xodr
python mocks/mock-d-data/tools/xodr_to_map.py Town06.xodr --id carla_town06 --name "CARLA Town06"     --carla --frames carla_town06 --source "<url>" --license "<one line>" --license-file LICENSE     --note "<caveat shown in the page>"
```

`--carla` flips y: CARLA's world y is OpenDRIVE's y negated, and CARLA scenes are stored in CARLA's
axes. Only line and arc geometry is read (all CARLA towns); spirals and cubic curves would need
adding to `parse`.

**nuPlan** (GeoPackage). For the four live drives this is done for you: `python -m integration.setup_map`
(run by `python start.py`) finds `nuplan-maps-v1.0/maps/us-nv-las-vegas-strip/<version>/map.gpkg`, crops
it to the drives, writes `maps/nuplan_las_vegas.js`, and `integration/drives.py` links each drive with
its `provenance.source.origin_xy` as the offset. By hand, for another scene, link it and convert:

```
# in drive.js, on each nuPlan scene: "map": {"id": "nuplan_las_vegas", "offset": [origin_x, origin_y]}
python mocks/mock-d-data/tools/gpkg_to_map.py map.gpkg --list
python mocks/mock-d-data/tools/gpkg_to_map.py map.gpkg --id nuplan_las_vegas --name "nuPlan Las Vegas"     --source "nuPlan maps v1.0, us-nv-las-vegas-strip" --license "nuPlan dataset terms"
```

`--list` shows the file's layers and how each is used; `--layer NAME=KIND:TYPE[:J]` changes one
(KIND `lane`, `area`, `mark` or `skip`). The default table (`LAYERS` in the script) uses nuPlan's
layer names (lanes, intersections, crosswalks, walkways, car parks, stop lines, boundaries). Things to know:

- nuPlan's `map.gpkg` stores lon/lat (EPSG:4326), while its logs (and so the converted scenes) are in UTM
  metres (EPSG:32611 for Las Vegas). The converter projects lon/lat layers to UTM (`--utm-zone`, default
  the map centre's zone); checked on all four drives: the ego is on a mapped lane at 100% of its samples,
  other vehicles at 94-100%.
- `xtalk/nuplan.py` saves the origin it subtracts in `provenance.source.origin_xy`: that is the offset.
- nuPlan's map licence is the dataset's (non-commercial) one, unlike Town06's MIT, so the generated file
  is git-ignored like the drives.

**Anything else**: write a file that pushes an object of this shape, and list it in `maps/index.js`:

```
window.MOCKD_DATA.maps.push({
  id, name, source, license, axes, notes: ["shown in the about box"],
  frames: ["coordinate_frame values"], scenes: ["scene ids"],
  bbox: [x0, y0, x1, y1],                                // the area the file covers
  lanes: [{t: "driving" | "shoulder" | "sidewalk" | "median" | "parking" | ..., j: 0 | 1 (in a junction), p: [x, y, x, y, ...]}],
  marks: [{t: "solid" | "broken" | "curb" | ..., c: "white" | "yellow", w: metres, j: 0 | 1, p: [...]}],
  areas: [{t: "crosswalk" | "walkway" | "carpark" | "stop_line", p: [...]}],
  junctions: [{id, hull: [...]}]                         // for placing the signal head
})
```

Polygons and lines are flat `[x, y, x, y, ...]` lists in the map's own axes.

### Town06 and the study scenes

The study scenes are stored in CARLA Town06 coordinates, so the real roads are drawn under them;
`synthetic_cut_in` is labelled `local` but was built in Town06 coordinates, so `drive.js` links it
by name. Fit: nearly every road user drives on mapped lanes. The exceptions are the crossing car in
`crossing_vehicle` (agent 2), which crosses where Town06 has no road, and agents 8 and 9 in
`multi_vehicle`, off the right edge for about a third of their tracks. The file has no signals, stop
lines or crosswalks; when a scene commands a light, the signal head goes where the ego's path enters
the next junction.

Left and right: the scenes use X-CPS's counter-clockwise convention, which is the mirror image of the
world CARLA rendered (its front-camera images). The view follows the scenes' convention, so it
agrees with the answers' "left" and "right"; drawn this way, Town06 appears mirrored.

## Session transcript

The page records the session as it goes. When the box in Settings → Session transcript is ticked
(off by default; the choice is remembered in this browser), it downloads it as one JSON file,
`mock-d-session_<start time>.json`, when the session ends:
- Reset;
- reload;
- closing the tab;
- navigating away.

It only does this if at least one question was asked. With the box unticked, nothing is downloaded
automatically.

Settings → Session transcript has:
- the switch for the automatic download (off by default);
- **Download now**, which saves the current session without ending it;
- **Previous session**, which downloads the last ended session again.

While the session is open, the page keeps a copy in the browser's `localStorage`, saved every 2 s.
If the tab crashes, the next load of the page keeps that copy as the previous session, marked "not
closed cleanly", and downloads it when automatic downloads are on.

Format `mock-d-session/1`:

| Key | What it holds |
|---|---|
| `started`, `ended`, `end_reason`, `summary` | when the session ran (ISO and local time), what ended it, and the counts: questions, answers, offers, emotion corrections, how far the drive got |
| `transcript` | the conversation as plain lines, in order, including play/pause, seek and setting changes. Format: `[drive clock · scene N id scene-time · local time] Who (how asked): text` |
| `turns[]` | one record per question: see the list below |
| `conversation[]` | every line said by the passenger or the car (questions, quick answers, answers, re-styled answers, unasked offers), each with an `at` stamp |
| `activity[]` | everything else the passenger did: drive started, paused or resumed, timeline jumps, each setting changed, the car held while asking, moments opened, offers held back |
| `drive`, `settings_at_start`, `settings_now`, `environment`, `answers_from` | the scene list (with each scene's map), settings, browser, and where the answers came from |

Each `turns[]` record holds:
- the question, and how it was asked:
  - typed;
  - a suggested question clicked;
  - simulated speech;
  - browser speech recognition;
  - auto-asked;
- `asked`: when it was asked, plus the scene frame of that moment;
- `situation_when_asked`:
  - speed;
  - driving context and events;
  - the traffic light;
  - the car ahead;
  - the five nearest road users, with direction, distance and speed;
- `emotion`: the estimate, the belief, the style used and any corrections, plus where it came from
  (`source`: the emotion server or the offline stand-in, and the `model`), the words' label and sensor
  model, the voice's tension when the voice was used, what was heard (spoken questions) and the
  measured `timings_ms`;
- `about`: the road user and moment the question was resolved to;
- `answer`: the quick answer, the final answer (with what was held back during an event), any re-styled versions, the wait, what changed meanwhile, the "based on" facts and the backend status.

Every `at` stamp gives:
- `wall_time` (ISO, UTC) and `local_time`;
- `session_s`, the seconds since the page opened or was reset;
- `drive_s` and `drive_clock`, the time in the simulated drive;
- `scene_number`, `scene` and `scene_time_s`, the scene and the moment within it.

With the live backend, `turns[].answer.backend` holds the reply's source and status.

## What is in `fake-backend.js`, and what replaces it

| Key | Used for | Replaced by |
|---|---|---|
| `sceneLabels` | timeline and scene-card names | the scene's own description |
| `events` | context level (active / notable / cruising), proactive offers, timeline markers | an event detector over the live tracks |
| `offlineEmotionCues` | offline stand-in text classifier feeding the page's copy of the HMM, used only when the page is opened without the emotion server (labelled "offline stand-in, not the model") | already replaced when served by `integration/emotion_server.py` |
| `latencySeconds`, `latencyStages` | when the ack, quick and full answers arrive; Pipeline tab | the reply's `latency_s` |
| `script` | the six scripted questions: when they fit, how memory resolves them, answers in four styles | `integration.session.Session.ask` |
| `unscripted` | answer to any other question | the backend's answer |
| `proactive` | messages offered without being asked | a proactive generator |
| `resolution` | agent / moment a question was resolved to (Memory tab) | the reply's `resolution` |
| `attribution` | invented KernelSHAP features and importances (Evidence and Prompt tabs) | the reply's `evidence` |
| `replyMeta` | LLM call count and cost in the reply | the reply's `llm_calls`, `cost_usd` |

The page itself keeps the mechanics (playback, map drawing, chat/voice, the
explain drawer) and the real parameters: the HMM transitions, the classifier's confusion matrix,
the style directives and the answer prompt templates from `integration/prompts/`.

## Plugging in real data

- **The real emotion estimate:** `python -m integration.emotion_server`, then open
  http://127.0.0.1:8765/ (see `integration/README.md`, "The emotion server"). The classifier, HMM,
  voice tension and style then come from the team's code; only the answers stay scripted.
- **Another drive:** replace the object in `drive.js` with the same shape (documented at the top of
  the file), and add a map for its scenes as above; scenes with no map get the straight road.
- **The real backend, a piece at a time:** change one function in `fake-backend.js` to return real
  values, keeping its signature. For example, `attribution` could read precomputed evidence from
  `integration/precompute.py`.
- **The real backend, all at once:** Settings → Backend → Live sends each question to an HTTP
  endpoint and uses its `Session.ask`-shaped reply instead of `script`. That server is
  `integration/live_server.py` (`python start.py`; see "Live mode" above).
