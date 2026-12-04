# talk-to-your-waymo

A conversation layer for X-CPS, the research system that explains an autonomous vehicle's driving
decisions in natural language. X-CPS answers one question about one moment of a 12.4 s recorded
scene. This project extends it in two directions:

1. **Continuous conversation.** The car keeps driving while the passenger talks, and the system
   remembers what has been discussed: follow-ups such as "is that the same car?" or "why did it
   do that again?" resolve against earlier turns, and every answer stays tied to the moment it
   was asked about.
2. **Emotion- and context-adaptive explanations.** The answer adapts to the passenger's estimated
   state (calm, curious, anxious, confused) and to the driving situation (an event in progress
   gets one sentence; calm cruising allows detail).

X-CPS is used as an **unmodified dependency**, pinned to one commit as a git submodule. Nothing
in `external/xcps-shared` is edited; everything new lives in this repo.

## Repository layout

```
talk-to-your-waymo/
  external/xcps-shared/   X-CPS, git submodule, pinned, never edited
  conversation_memory/    multi-turn memory on top of X-CPS (xtalk; see its README)
  integration/            speech + emotion + memory + X-CPS in one conversation; what still has to change
  mocks/                  three clickable, offline HTML mock UIs
  emotion_classifier/     question-emotion classifiers, the HMM over a ride, dashboard, and speech
                          input (push-to-talk words + voice arousal); see its README
  docs/REPO_NOTES.md      how X-CPS works, with every claim cited to its file
  docs/INTEGRATION.md     how each feature wraps X-CPS without modifying it
  README.md
  .gitignore
```

## Start the whole system

On a new computer (Windows, macOS or Linux), set it up first with **[SETUP.md](SETUP.md)**:
clone with `--recursive`, one data zip from Box, a conda env or venv, then `python install.py`. Then:

```
python start.py          # or double-click start.bat (Windows) / start.command (macOS)
```

Opens mock D (`mocks/mock-d-dashboard.html`) at http://127.0.0.1:8765/ with nothing scripted:
conversation_memory's real nuPlan drives (nu_01 ... nu_04, picked in the header), events found in
their tracks, the team's emotion estimate, and every question answered by conversation memory +
X-CPS + our answer prompt. Answers are written by gpt-4o when an OpenAI key is in
`conversation_memory/.env` (or `OPENAI_API_KEY`), otherwise by a free model on this computer
(Qwen2.5-1.5B-Instruct, ~3 GB download the first time). The first run builds the drives from the
nuPlan-mini logs (`--nuplan <folder of .db files>`, default `~/Downloads/nuplan-v1.1_mini/data/cache/mini`;
a few minutes) and the real road map under them from nuPlan's Las Vegas HD map (`--nuplan-maps`,
default `~/Downloads/nuplan-maps-v1.0`; without it the road is drawn illustrative), with each drive's
traffic lights as recorded in its log. Session logs (the JSON transcript of each session) are
not downloaded unless you tick Settings → Session transcript. `?drive=nu_03&t=35` in the URL
opens a drive at a given second. Details: `integration/README.md`, "Live mock D".

## Setup

The GitHub repository is https://github.com/tobasummandal/talk-to-your-waymo (private).

```
git clone --recurse-submodules https://github.com/tobasummandal/talk-to-your-waymo.git
```

For a clone made without `--recurse-submodules`:

```
git submodule update --init
```

The X-CPS repository (`https://github.com/guochenghe-wilson/xcps-shared`) is **private**. Every
collaborator needs read access to `guochenghe-wilson/xcps-shared` on GitHub, and git must be able
to authenticate to it over HTTPS (for example with `gh auth login` followed by
`gh auth setup-git`). Without access, the clone of this repository succeeds but the submodule
fetch fails.

Running X-CPS itself (Python 3.11, its own dependencies, an OpenAI key for live answers) is
described in `external/xcps-shared/README.md`; `docs/REPO_NOTES.md` §5 explains how to import it
from the submodule without installing into or writing to it. The mocks need none of this.

## Pinned X-CPS commit

| | |
|---|---|
| Submodule path | `external/xcps-shared` |
| Remote | `https://github.com/guochenghe-wilson/xcps-shared` |
| Pinned commit | `6d4e683b93ebade4c7dfacb6bbaffd6ea043ceb3` (`main` HEAD when added; message "xcps share release") |

Check the pin:

```
git submodule status        # expect " 6d4e683b93ebade4c7dfacb6bbaffd6ea043ceb3 external/xcps-shared ..."
```

A leading `+` means the checked-out submodule commit differs from the pin; `-` means it is not
initialised.

**Updating the pin deliberately** (never by committing inside the submodule):

```
git -C external/xcps-shared fetch origin
git -C external/xcps-shared log --oneline HEAD..origin/main     # review what changed
git -C external/xcps-shared checkout <new full SHA>
git add external/xcps-shared
git commit -m "Bump X-CPS pin to <short SHA>: <reason>"
```

Then update the SHA in this README, re-check every file and function cited in
`docs/REPO_NOTES.md` and `docs/INTEGRATION.md` against the new commit (the integration relies on
`LLMClient`, `Question.agent_id`, `explain_xcps(classification=, key_info=)`, `SceneContext`,
`DefaultModels` and the evidence builders in `explain/answers/why.py`), and note the bump in the
commit message.

## Attribution

This project builds on X-CPS.

- **Repository:** `guochenghe-wilson/xcps-shared`, commit `6d4e683b93ebade4c7dfacb6bbaffd6ea043ceb3`,
  shared with the team by Guocheng He.
- **Paper:** **TODO: the X-CPS paper title, authors and venue.** The pinned repository contains no
  paper title, author list or citation (checked in `README.md`, `docs/`, `pyproject.toml` and
  `src/`), so none is given here rather than guessed. Fill in from the authors.
- **License:** the pinned X-CPS commit has no license file and no license field in its
  `pyproject.toml`. Treat it as all rights reserved; redistribution beyond the collaboration needs
  the authors' permission. The study scenes derive from nuPlan-mini, which has its own dataset
  terms.

## The mocks

Three single-file HTML pages in `mocks/`. Each works offline from `file://` (open it in any
current browser by double-clicking): all CSS, JavaScript and scene data are inline, nothing is
fetched, and no LLM is called. All answers are scripted; the numbers inside them are computed in
the page from the embedded X-CPS tracks at the moment each question is asked.

**Data.** The drive plays six 12.4 s scenes back to back, labelled in every mock as a simulated
long drive: `multi_vehicle` → `crossing_vehicle` → `red_light` → `synthetic_cut_in` →
`multi_vehicle` → `crossing_vehicle` (74.4 s). Five segments are the real X-CPS study scenes
(tracks, recorded detector scores, recorded 0.5 s planner output; the console also shows every
10th front-camera frame). The fourth is **synthetic**, generated in the X-CPS scene format,
because the shipped scenes contain no cut-in or braking (the ego holds ~10 m/s throughout every
study scene). Lanes in the top-down views are illustrative; X-CPS scenes have no map.

**Scripted conversation** (identical in all three mocks, for comparison):

| # | When | Passenger | Estimated state | What it shows |
|---|---|---|---|---|
| — | 0:12.4 | (proactive) "A car is crossing 60 m ahead…" | — | unprompted explanation of an event |
| t1 | 0:04 | What is the car paying attention to right now? | calm | full-detail answer while cruising |
| t2 | 0:12.9 | Wait, is that car going to hit us?! | anxious | "that car" resolves to the crossing car; one sentence during the event; the full answer arrives 20 s later in a new scene and is flagged "things changed since you asked" |
| t3 | 0:17 | Is that the same car that was in front of us before? | calm | memory: compares the car from t2 with the lead car from t1 (and notes that both scenes have an "agent 2") |
| — | 0:27.8 | (proactive) "The light ahead just turned red. Heads-up: this research car's planner does not use traffic lights…" | — | honest explanation of a real X-CPS limitation |
| t4 | 0:29 | I don't get it, the light is red, so why aren't we slowing down? | confused | plain language plus analogy, capped at three sentences for a notable event |
| — | 0:41.0 | (proactive) "A car is cutting in 9 m ahead…" | — | synthetic cut-in |
| t5 | 0:42 | Why are we braking so hard?? | anxious | one reassuring sentence during hard braking |
| t6 | 0:51 | Why did it do that again? What exactly made it brake, which inputs? | curious | "that" + "again" resolve to the braking explained in t5; technical answer about that earlier moment |

Each mock has an **auto-ask** switch that asks these at their times, suggested-question buttons
that appear when a question fits the moment, and a free-text box (the emotion estimator runs on
any text; unscripted questions get a labelled placeholder answer).

### A. `mocks/mock-a-passenger.html`: passenger display

An in-car tablet or centre screen. Large speed and context line, a calm top-down view, short
answers, and proactive alerts as a toast. Every answer goes through ack ("Got it, looking at
0:12.9…") → italic quick answer → full answer, with a countdown. During events only the first
sentence shows; "More" reveals the rest. A "Remembering" strip lists the cars and actions in
memory. Tapping the emotion pill shows the estimate, its confidence and reason, and lets the
passenger choose a different state (optionally for later questions). "Based on" chips and timeline
markers open a snapshot of the exact moment.

### B. `mocks/mock-b-console.html`: researcher / study console

For the user study and the class demo. Scene playback with a scrubber (segment bands, event,
question and proactive markers; click to seek), front-camera frames, live facts (speed,
acceleration, lead vehicle, light command versus detector score, context level, study condition).
Study controls: keep-driving versus pause condition, LLM latency (X-CPS today ~20 s for why/why-not,
a ~5 s target, instant), playback speed, reset, and a JSON session log. The transcript shows every
phase, staleness notices, withheld text and suppressed proactive messages (with the reason). The
turn inspector has tabs for **Emotion** (estimate, cues, override), **Context** (level, rule,
events, staleness check), **Memory** (resolution trace, entity table keyed `scene:agent`, last
explained action, turn history), **LLM input** (the data subset), **Prompt** (the exact text that
would be sent), **Latency** (per-stage pipeline estimate) and **Variants** (the same question
answered for all four states).

### C. `mocks/mock-c-voice.html`: voice-first, ambient

A status orb (listening, thinking with countdown, speaking, idle), large captions revealed word by
word as if streamed, a "what I heard" line with the emotion estimate and override chips, and event
cards with mini top-down snapshots for events, questions, grounding links and "things changed"
notices. "Hold to talk" simulates speech by transcribing the next scripted question. A toggle
switches between **pause the car while answering** and **keep driving**; each completed drive adds a
row to a comparison table (answers, stale answers, total time the car was held, average drive time
elapsed while waiting). Optional speech output uses the browser's built-in voice and is off by
default.

### How the mocks answer the advisor's questions

| Question | Where to look | Answer the mocks propose |
|---|---|---|
| How does continuous Q&A actually work? | B → Memory tab; A → Remembering strip; t3, t6 | Each turn stores the moment asked, the resolved cars (keyed by scene and id) and the ego action explained. Follow-ups are resolved against that memory before calling X-CPS, which receives a self-contained question with `Question.agent_id` and `time_s` set (`docs/INTEGRATION.md` §1). |
| Does the AV keep moving or pause? | C → mode toggle and comparison table; B → condition switch | Both are implemented. At X-CPS's ~20 s latency, keep-driving made 4 of 6 full answers stale in the scripted drive (an average of 14.5 s of driving during each wait); pause made none stale but held the car 87 s in total. The proposed design keeps driving, answers instantly with a provisional answer from scene data, ties the full answer to the moment asked, and flags what changed. Pause remains a study condition, since a real car cannot stop to talk. |
| How is emotional state defined and detected? | B → Emotion tab; the emotion pill in A, the "I hear" line in C | Four states (calm, curious, anxious, confused) estimated from the wording with a transparent cue lexicon, shown with confidence and reason, always overridable by the passenger; overrides double as labels for evaluating the estimator (`docs/INTEGRATION.md` §2). |
| What changes per state, and why adapt? | B → Variants tab; override any turn in A or C | Anxious: short, the current safety fact first. Curious: planner, predictor and attribution detail with numbers. Confused: plain words and an analogy. Calm: about three sentences. The facts are identical across states; only length, vocabulary and ordering change. One answer cannot serve all four: the curious t6 answer is ~120 words of planner detail that an anxious passenger at 0:42 cannot absorb. |
| How does driving context factor in? | B → Context tab; "withheld by context rule" lines; A's context pill | Events detected from the tracks set a level: active (crossing, cut-in, hard braking) → one sentence, the rest deferred; notable (red light, a car passing) → at most three sentences; cruising → full detail. Context also drives proactive explanations, with a cooldown and suppression while the passenger is mid-question. |
| How does this extend the real-time explanation paper? | B as the study instrument | That paper evaluated real-time explanations; it did not generate them. Here X-CPS generates them from the driving stack's own evidence, and this layer makes them real-time and conversational: instant provisional answers, staleness handling, proactive offers, memory and adaptation. The console logs every turn (state, context, latency, staleness, the exact data used), so the paper's evaluation can be rerun on generated explanations and on the pause versus keep-driving conditions. **TODO:** add the paper's citation. |

## Documentation

- `docs/REPO_NOTES.md`: what X-CPS does end to end, the scene format, per-timestep data, the
  question → prompt → GPT-4o path, latency sources, entry points and packaging, the license, and the
  verdict on the four facts known before the code was read (scene length, nuPlan training, GPT-4o,
  ~20 s answers).
- `docs/INTEGRATION.md`: for each feature, the X-CPS functions to call or wrap, and the features
  that need a workaround (answer format, streaming, cancellation, online context, long drives,
  output location), with the least invasive option for each.
