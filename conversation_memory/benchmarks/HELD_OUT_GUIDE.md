# Writing held-out conversations

The conversations in `conversations.json` were written by the same person who wrote the memory's
rules, so the memory scores on them are optimistic. A fair score needs conversations written by
someone who has **not** read `src/xtalk/memory/resolve.py`. Please don't open it before you finish.

## What to write

10-15 conversations, 3-6 turns each, in a new file `benchmarks/held_out.json` with the same layout
as `conversations.json`. The existing held-out set is `benchmarks/independent_test.json` (merged from
`held_out_parts/`); add new conversations to a separate file. Ask the way a curious or nervous passenger would, including the shortcuts
people use in a real conversation: "it", "that car", "then", "the other one", "and the one
behind?", "a few seconds ago", "why?", "now". Vary the wording; don't copy the existing file.

Each turn:

```json
{"text": "What was it doing then?", "asked_at": 7.5,
 "gold": {"agent": 2, "time_s": 6.0, "category": "B"}}
```

- `asked_at`: when the passenger asks, in seconds into the drive. Keep it increasing; the car
  keeps driving between questions.
- `gold.agent`: the road user the question is really about (`null` for the ego car or the light).
- `gold.time_s`: the moment the question is really about (not when it is asked).
- `gold.category`: A fact ("what is / what color"), B behaviour ("what was X doing"), C why,
  D why not, E what if.

## What X-CPS can answer (stay inside this)

- A: ego speed or heading; a road user's *predicted* position or direction; the light's colour
  or red probability. Not a road user's current velocity.
- B: what a road user or the ego was doing.
- C: why the ego did something; how a road user influenced the ego.
- D: why the ego did not slow down, stop or react.
- E: what if the front camera failed; what if a road user were not observed from some time on;
  what if the light turned red. Not "what if agent 2 accelerated" (that needs CARLA).

## Scenes and road users

Look at the drive first: `xcps viz animate --scene <scene>` (study scenes only; run from
`external/xcps-shared`) or `xtalk chat --scene <scene> --offline` (any scene), whose answers list
where every road user is.

| Scene | Length | Road users |
|---|---|---|
| `red_light` | 12.4 s | agent 2, behind and to the left; the light turns red at 3 s |
| `crossing_vehicle` | 12.4 s | agents 2, 10, 11 |
| `multi_vehicle` | 12.4 s | agents 1-12 |
| nuPlan drives (`scenes/`) | 1-3 min | see `scenes/<name>/scene.json` |

Name a road user by id the first time ("agent 11"). In `red_light`, "the vehicle behind" is fine
(it is agent 2). In the other two study scenes, avoid "on the left/right" for first mentions: X-CPS's
computed sides disagree with the study's labels there (see the README's caveats). After the first
mention, refer to road users however a passenger would.
