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

X-CPS (He et al., FMSys 2026; see Attribution) is used as an **unmodified dependency**, pinned to one commit as a git submodule. Nothing
in `external/xcps-shared` is edited; everything new lives in this repo.

## How it works

A passenger rides through a recorded nuPlan drive in Las Vegas and asks questions, typed or spoken.
Each question goes through four parts:

```
question (typed, or spoken: push-to-talk, transcribed by faster-whisper)
   |
   +--> emotion           how the passenger seems to feel, and so how to answer
   |                      (GPT-2 question classifier, calibrated + HMM over the ride + voice tension -> style)
   |
   +--> conversation      which road user and which moment the question is about, what has
   |    memory            changed since, and the earlier turns
   |
   +--> X-CPS             reads the question, grounds it in the scene, attributes the car's
   |                      decision to its inputs, and builds the evidence
   |
   +--> our answer stage  writes the answer from X-CPS's evidence in the chosen style, sized to
                          the driving situation, and streams it to the dashboard
```

| Part | Where | What it adds |
|---|---|---|
| Emotion and speech | `emotion_classifier/` | question-emotion classifiers, the HMM over a ride, push-to-talk transcription and voice arousal, and the policy that turns the estimate into an answer style |
| Conversation memory | `conversation_memory/` (package `xtalk`) | multi-turn memory on top of X-CPS: resolving "that car" and "again", the nuPlan drives, and the benchmark that measures it |
| Integration | `integration/` | the glue: one `Session` per ride, our last answer stage, events and proactive offers found in the tracks, the drives' traffic lights, and the live server |
| Ride dashboard | `mocks/mock-d-dashboard.html` | what the passenger sees: the car on nuPlan's HD map with the recorded traffic lights, the conversation, the emotion estimate and, in an Explain drawer, the evidence and prompt behind each answer |

Around the questions, the system also watches the drive: events found in the tracks (hard braking,
a car cutting in or crossing, a red light) set how long an answer may be and trigger short
proactive offers. Answers are written by gpt-4o when an OpenAI key is set, otherwise by a free
model on the computer (Qwen2.5-1.5B-Instruct).

The design behind each part, and how it wraps X-CPS without modifying it, is in
`docs/INTEGRATION.md`; the measured timings and what still has to change are in
`integration/README.md`.

## Run it

Set up a new computer (Windows, macOS or Linux) with **[SETUP.md](SETUP.md)**: clone with
`--recursive`, one data zip from Box, a conda env or venv, then `python install.py`. Then:

```
python start.py          # or double-click start.bat (Windows) / start.command (macOS)
```

The dashboard opens at http://127.0.0.1:8765/. Pick a drive (nu_01 ... nu_04) in the header and
press **Start drive**. Answers use gpt-4o when an OpenAI key is in `conversation_memory/.env` (or
`OPENAI_API_KEY`), otherwise the local model (~3 GB download the first time).

- **Session logs:** the JSON transcript of a session is downloaded only when Settings → Session
  transcript is ticked.
- **A given moment:** `?drive=nu_03&t=35` in the URL opens a drive at that second.
- **Rebuilding from nuPlan:** the drives, the map and the lights come with the data zip. With the
  nuPlan-mini logs and maps instead, `start.py` builds whatever is missing:
  - `--nuplan <folder of .db files>`, default `~/Downloads/nuplan-v1.1_mini/data/cache/mini`; a few
    minutes per drive;
  - `--nuplan-maps`, default `~/Downloads/nuplan-maps-v1.0`; without the map, the road is drawn
    illustrative.

Details: `integration/README.md`, "Live mock D".

The four HTML mock UIs (A-C offline, D the dashboard above) also play a scripted drive with no
setup at all: open them from `file://`. See **[mocks/README.md](mocks/README.md)**.

## Repository layout

```
talk-to-your-waymo/
  external/xcps-shared/   X-CPS, git submodule, pinned, never edited
  conversation_memory/    multi-turn memory on top of X-CPS (xtalk; see its README)
  integration/            speech + emotion + memory + X-CPS in one conversation, and the live
                          server behind mock D; see its README
  mocks/                  four HTML mock UIs: A-C offline single files, D the ride dashboard
                          (scripted from file://, live with start.py); see its README
  emotion_classifier/     question-emotion classifiers, the HMM over a ride, dashboard, and speech
                          input (push-to-talk words + voice arousal); see its README
  docs/REPO_NOTES.md      how X-CPS works, with every claim cited to its file
  docs/INTEGRATION.md     how each feature wraps X-CPS without modifying it
  SETUP.md                setting up a new computer (git, one data zip from Box, conda or venv)
  install.py              installs the packages and the data into the active environment
  requirements.txt        the packages the whole system needs
  start.py                starts the whole system (start.bat / start.command to double-click)
  README.md
```

## Access to the code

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

Running X-CPS on its own (its dependencies, an OpenAI key for live answers) is described in
`external/xcps-shared/README.md`. `install.py` installs it into your environment from the
submodule (`pip install -e`), which writes nothing into the submodule's tracked files.
`docs/REPO_NOTES.md` §5 has the details. Mocks A-C, and mock D from `file://`, need none of this.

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
- **Paper:** Guocheng He, Lingwen Deng, Ziyan An and Meiyi Ma, "X-CPS: A Top-Down Hierarchical
  Framework for Explaining Learning-enabled Cyber-Physical Systems", in *2026 IEEE 3rd International
  Workshop on Foundation Models for Cyber-Physical Systems & Internet of Things (FMSys)*, 2026,
  pp. 67-72, doi:[10.1109/FMSys72110.2026.00020](https://doi.org/10.1109/FMSys72110.2026.00020).

  ```bibtex
  @INPROCEEDINGS{11643634,
    author={He, Guocheng and Deng, Lingwen and An, Ziyan and Ma, Meiyi},
    booktitle={2026 IEEE 3rd International Workshop on Foundation Models for Cyber-Physical Systems & Internet of Things (FMSys)},
    title={X-CPS: A Top-Down Hierarchical Framework for Explaining Learning-enabled Cyber-Physical Systems},
    year={2026},
    pages={67-72},
    doi={10.1109/FMSys72110.2026.00020}}
  ```
- **License:** the pinned X-CPS commit has no license file and no license field in its
  `pyproject.toml`. Treat it as all rights reserved; redistribution beyond the collaboration needs
  the authors' permission. The drives derive from nuPlan-mini, which has its own non-commercial
  dataset terms: the Box data folder is shared with the team only.

## Documentation

- `SETUP.md`: setting up a new computer.
- `mocks/README.md`: the four mock UIs, the scripted drive and conversation, and how the mocks
  answer the advisor's questions.
- `mocks/mock-d-data/README.md`: mock D's data, maps, live mode and session transcript.
- `integration/README.md`: the integration layer, the live server behind mock D, the emotion
  server, measured timings.
- `conversation_memory/README.md`, `emotion_classifier/README.md`: the two components.
- `docs/REPO_NOTES.md`: what X-CPS does end to end, the scene format, per-timestep data, the
  question → prompt → GPT-4o path, latency sources, entry points and packaging, the license, and the
  verdict on the four facts known before the code was read (scene length, nuPlan training, GPT-4o,
  ~20 s answers).
- `docs/INTEGRATION.md`: for each feature, the X-CPS functions to call or wrap, and the features
  that need a workaround (answer format, streaming, cancellation, online context, long drives,
  output location), with the least invasive option for each.
