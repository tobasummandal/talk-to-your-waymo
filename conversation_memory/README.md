# Conversation memory

X-CPS ([paper](https://doi.org/10.1109/FMSys72110.2026.00020),
[code](https://github.com/guochenghe-wilson/xcps-shared)) answers one question at a time: each
question is read on its own, at the moment it is asked. Passengers do not talk that way. They
ask "Why did we keep going?", then "Was the light red then?", then "And the car behind?", while
the car keeps driving. This part of talk-to-your-waymo adds the **memory** that carries a
conversation: which road user and which moment a follow-up means, what changed in the scene
since the last question, and what the conversation has covered, handed to the prompt as one
structured context. The Python package is `xtalk`, with the command `xtalk`.

## Dependency on X-CPS

X-CPS is a dependency, not a fork: nothing here copies or modifies its code. It is pinned in
two places:

- **`../external/xcps-shared`**: the repository's git submodule, fixed at X-CPS commit
  [`6d4e683`](https://github.com/guochenghe-wilson/xcps-shared/tree/6d4e683b93ebade4c7dfacb6bbaffd6ea043ceb3)
  (see the top-level README for access and updating the pin).
- **`pyproject.toml`**: `xcps` is listed as a dependency and installed editable from the submodule
  (`[tool.uv.sources]`). It has to be editable because X-CPS finds its `data/` and
  `checkpoints/` from its own source folder. Its `outputs/` and `src/xcps.egg-info/` then land
  inside the submodule, both ignored by X-CPS's `.gitignore`, so the submodule stays clean.

`xtalk run` warns if the installed X-CPS is at a different commit (`xtalk.XCPS_COMMIT`); update
that constant together with the pin.

## Install

On a new computer, follow the top-level `SETUP.md`:
1. `git clone --recursive`;
2. make a conda env or venv;
3. run `python install.py`.

`install.py` installs the root `requirements.txt`, which installs X-CPS editable from
`external/xcps-shared` and then this package (`-e conversation_memory`). It also unpacks the four
built nuPlan drives from the Box data zip.

Tests: `python -m pip install pytest`, then `python -m pytest conversation_memory -m "not slow"`.

Installing this folder on its own works with uv (`uv venv -p 3.11 && uv pip install -e .`), which
reads `[tool.uv.sources]`. Plain pip works only when X-CPS is already installed from the submodule;
otherwise it looks for `xcps` on PyPI.

**macOS + iCloud Desktop.** iCloud's Desktop sync marks `.pth` files hidden, and Python 3.11.13+
skips hidden `.pth` files, so editable installs stop importing (`No module named 'xcps'`). The
environment has a `sitecustomize.py` in its `site-packages` that adds both `src/` folders to
`sys.path` instead. Moving the projects out of `~/Desktop` (e.g. to `~/code/`) avoids the issue
and also stops iCloud from syncing gigabytes of `torch`.

**API key.** Copy `.env.example` to `.env` and put in a key from a **separate OpenAI project with
its own spending limit**. `.env` is git-ignored. (`python install.py --openai-key sk-...` at the
repository root writes it for you.)

## Commands

```
xtalk run --offline --fast --name dry        # whole pipeline, no key, no cost (fake answers)
xtalk models                                 # model ids the key can use: check Sol's exact id
xtalk run --name main                        # gpt-4o and sol, all three variants
xtalk report runs/main                       # scores -> runs/main/report.md
xtalk judge runs/main                        # optional LLM grading of every answer
xtalk spend                                  # dollars spent so far, against the budget
xtalk chat --scene red_light --model sol     # talk to it; "@7.5 question" asks at 7.5 s
```

`run` resumes: re-running the same `--name` skips conversations already written. LLM replies and
attribution scores are cached (`cache/`), so re-runs and reports cost nothing.

## The experiment

Every turn goes through X-CPS's own pipeline with the same language model. Only the way the
conversation is carried differs:

| Variant | What it does |
|---|---|
| `none` | X-CPS as published: each question on its own, at the moment it is asked |
| `transcript` | The naive fix: earlier questions and answers pasted in front of the question |
| `memory` | This project: road user and moment resolved from memory, previous question type kept for "And agent 8?", scene updates since the last turn |

Two models (`configs/models.yaml`): **gpt-4o**, the model X-CPS was built and evaluated with, and
**sol** (GPT-6.1 Sol). The 2 x 3 grid separates what memory adds from what a newer model adds.

**Benchmark** (`benchmarks/conversations.json`): 8 scripted conversations, 34 turns, on the three
X-CPS scenes, with gold labels for each turn: the road user, the moment and the question type.
`benchmarks/long_drives.json` adds 4 conversations, 40 turns, over 2-minute nuPlan drives (run it
with `--conversations benchmarks/long_drives.json`).

**Metrics** (`src/xtalk/metrics.py`), reported on follow-up turns (turn 1 is the same question
in every variant):

- `grounded_ok`: X-CPS answered about the right road user *and* the right moment (from its own
  `grounding.json`); also split into `agent_ok` and `time_ok`;
- `category_ok`, `answered`, `names_gold_agent`;
- `repetition`: word overlap with earlier answers (the same answer given again);
- `latency_s`, `prompt_tokens`, `cost_usd` per turn;
- with `xtalk judge`: `judge_on_target`, `judge_contradiction`, `judge_helpful`.

## Handing the memory to the prompt

`memory.context.prompt_context` returns everything the memory knows when a question is asked.
Every turn of a `memory` run stores it under `context` in `runs/<name>/turns.jsonl`, so the
prompt can be designed against real examples:

| Key | Content |
|---|---|
| `question` | text and clock (`asked_at_s`) |
| `resolved` | road user and moment the question means, and how each was decided (`agent_source`, `frame_source`) |
| `focus` | what the conversation was about before this question |
| `recent_turns` | the last 3 turns in full |
| `earlier_turns` | one line per older turn |
| `entities` | every road user mentioned, with the turns that mentioned it |
| `scene_now`, `scene_at_question` | the scene at the clock and at the resolved moment |
| `update` | what changed since the previous turn, one sentence, or null |
| `events_since_last_turn` | the drive's events between the previous turn and now |

The current runs use X-CPS's own explanation prompt. A new prompt plugs in at
`runner._read_memory` / `explain_question`: the context is ready, the prompt is not written here.
(The app's own prompt is in `integration/`: `answer.py` and `prompts/`.)

## Layout

```
src/xtalk/
  cli.py               the `xtalk` command
  config.py            paths, configs/models.yaml, the API key
  memory/state.py      turns, focus, mentions
  memory/resolve.py    which road user and moment a follow-up means (the rules are listed there)
  memory/snapshot.py   the scene at a moment, what changed, the drive's timeline
  memory/context.py    the hand-off to the prompt
  nuplan.py            long drives from nuPlan logs
  runner.py            plays conversations through X-CPS in each variant
  llm.py               model override, parameter fallbacks, cache, spend ledger, budget stop
  evidence_cache.py    attribution scores cached on disk
  metrics.py, judge.py scoring
  oracle.py            perfect-reading ablation (python -m xtalk.oracle)
  offline.py           rule-based stand-in model for dry runs and tests
benchmarks/conversations.json    development set (study scenes)
benchmarks/long_drives.json      development set (nuPlan drives)
benchmarks/independent_test.json held-out test set (merged from held_out_parts/, drafted with held_out_kit/)
benchmarks/HELD_OUT_GUIDE.md, held_out_kit/, nuplan_camera/
configs/models.yaml    models, prices, budget
```

## Caveats (read before quoting numbers)

1. **The benchmark and the resolver rules were written together**, so the `memory` scores on
   `conversations.json` and `long_drives.json` are optimistic. Report the held-out set,
   `benchmarks/independent_test.json`. It has 10 conversations and 53 turns, drafted by Gemini from
   `held_out_kit/`, with every label checked by hand, and it was never used while building the
   memory. Run it with
   `xtalk run --name independent --conversations benchmarks/independent_test.json`.
2. **Position words vs. X-CPS's geometry.** In default mode X-CPS computes sides from positions
   and headings. For `crossing_vehicle` this puts agent 2 front-*right*, while the scene assigns
   it to the *left* camera and the study's `queries.json` calls it "on the left" (in `red_light`
   all three agree). The benchmark therefore names road users by id on first mention in those
   scenes. Worth raising with the X-CPS authors.
3. **X-CPS does not answer** `A_AGENT_OBSERVED` ("what was its velocity?") or what-ifs about a
   road user's new manoeuvre without CARLA (`needs_carla`); the benchmark avoids both.
4. **Prices and the Sol model id are unverified** (`configs/models.yaml`). Costs are computed
   from the token counts the API returns, so only the dollar figure depends on the price table.
5. **Study scenes are 12.4 s.** Longer drives come from nuPlan, with their own caveats: see "Long drives from nuPlan" below.

## Long drives from nuPlan

`src/xtalk/nuplan.py` reads nuPlan's log databases directly (SQLite; no devkit needed) and writes
1-3 minute stretches as X-CPS scenes in `scenes/<name>/`, in the same `local` frame as X-CPS's
nuPlan training scenes. Everything else (`xtalk run`, `chat`, the benchmark) finds them by name.

```
xtalk nuplan scan <nuplan-v1.1_mini>/data/cache/mini     # straight stretches with slow-downs/stops, best first
xtalk nuplan convert <mini>/2021.06.09.17.23.18_veh-38_02526_03027.db --start 242 --duration 120 --name nu_01 --run-models
xtalk chat --scene nu_01 --offline
```

The scan keeps stretches whose heading changes by less than 25 degrees, since the planner was trained
on 10 short scenes and is unreliable through turns. Conversion rules (frame rate, velocities, which
road users are kept, camera groups) are listed at the top of `nuplan.py` and in each scene's
`provenance.corrections`.

**Traffic lights.** `convert` leaves the traffic-light state out: `traffic_light_command` is null,
because knowing which light governs the ego needs nuPlan's map. So within `xtalk` (`run`, `chat`,
the benchmark), ask light questions on the study scenes. The app's integration layer recovers the
recorded lights with the HD map (`integration/traffic_lights.py`, cached in
`outputs/<drive>/traffic_lights.json`).

**The four drives used** (`benchmarks/long_drives.json`: 4 conversations, 40 turns). nuPlan-mini
(64 logs, 14.4 GB unzipped) was scanned straight from its zip one log at a time, and only these four
logs were unzipped (1.1 GB). All are Las Vegas, 120 s each:

| Scene | Log | `--start` | Road users | Avg speed |
|---|---|---|---|---|
| `nu_01` | `2021.06.09.17.23.18_veh-38_02526_03027` | 242 | 517 | 6.6 m/s |
| `nu_02` | `2021.07.16.18.06.21_veh-38_03231_03712` | 182 | 342 | 3.5 m/s |
| `nu_03` | `2021.06.09.11.54.15_veh-12_04366_04810` | 2 | 357 | 5.4 m/s |
| `nu_04` | `2021.06.09.12.39.51_veh-26_05620_06003` | 242 | 463 | 7.6 m/s |

`scenes/` and `outputs/` are git-ignored. `python install.py` (top-level `SETUP.md`) unpacks the four
built drives, with their model outputs and traffic lights, from the Box data zip. To rebuild them
from nuPlan-mini's logs instead, run these from the repository root:
1. `python -m integration.setup_drives --nuplan <folder of .db files>` (the `convert ... --run-models`
   step for all four; a few minutes per drive);
2. `python -m integration.traffic_lights --maps <nuplan-maps-v1.0>` for the lights.

**What is different on real drives.**

- *Crowds.* 40-100 road users are in view at once (the study scenes have 1-12). X-CPS copes: in
  default mode the planner gets the 19 nearest at each frame (`xcps/data/windows.py`); about a third
  are pedestrians on these drives. Memory snapshots keep the 8 nearest within 60 m plus every road
  user the conversation has mentioned (`memory/snapshot.py`, `NEARBY_M`, `MAX_NEARBY`); without the
  limit one update message ran to 4,300 characters.
- *The planner is weaker here.* Its 0.5 s plan against the recorded path:

  | Scenes | Mean plan error | Planned / actual distance travelled |
  |---|---|---|
  | study scenes | 0.8-1.4 m | 0.42-0.56 |
  | `nu_01`, `nu_03`, `nu_04` | 2.2-2.5 m | 0.24-0.32 |
  | `nu_02` (slowest) | 0.6 m | 0.30 |

  It plans to travel less than the car did everywhere, so whenever the car moves its plan reads as
  "braking". Explanations describe the planner's reasoning, which on these drives can differ from what
  the human driver did. Grounding metrics (right road user, right moment) do not depend on this.
