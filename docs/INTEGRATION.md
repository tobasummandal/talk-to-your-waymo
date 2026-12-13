# Integration plan: conversation layer around an unmodified X-CPS

X-CPS stays an unmodified, pinned dependency at `external/xcps-shared`
(`6d4e683b93ebade4c7dfacb6bbaffd6ea043ceb3`). Everything below lives in this repo. File and
function names refer to the pinned commit, relative to `external/xcps-shared/`; see
`docs/REPO_NOTES.md` for what each one does. Tags: **[confirmed from code]** = the named seam
exists with the stated signature/behaviour; **[inferred]** = a design judgement about how it will
behave once built.

## 0. Ground rules and the seams we rely on

| Seam | Where | Why it matters |
|---|---|---|
| `LLMClient` protocol: one method `complete(messages, *, model, temperature, max_tokens) -> str` | `src/xcps/explain/llm/client.py` | Every X-CPS LLM call goes through an injected client, so we can pass our own client to add style directives, conversation memory, streaming, timing and logging without touching X-CPS [confirmed from code]. |
| `Question(id, text, category, subcategory, time_s, prompt_revision, agent_id)` | `src/xcps/explain/question.py` | `agent_id` forces grounding to a specific road user (`question_grounding` → `ground_agent`), so our memory can resolve "that car" and hand X-CPS a fully resolved question [confirmed from code]. |
| `explain_xcps(ctx, q, llm, cfg, recorded, *, classification, key_info, models, edited)` | `src/xcps/explain/methods/xcps.py` | Accepts a precomputed `Classification` and `KeyInfo`, so we can classify with our own (single, faster) call and skip X-CPS's two query calls [confirmed from code]. |
| `SceneContext` protocol and `open_context(scene_dir, mode, outputs_dir)` | `src/xcps/explain/context.py` | All answers read the scene through this protocol, so we can supply our own context implementation (live/stitched) [confirmed from code]. |
| `DefaultModels` with a per-(context, frame, settings) attribution cache | `src/xcps/explain/methods/xcps.py` | We can subclass it to time and pre-compute attributions [confirmed from code]. |
| `ExplanationResult.evidence`, `evidence_minimal`, `prompt`, `messages`, `meta` | `src/xcps/explain/result.py` | Everything needed for grounding chips and the console inspector is already returned [confirmed from code]. |
| `XCPS_SHARE_ROOT` | `src/xcps/paths.py` `share_root` | Lets us run X-CPS against a share overlay in our repo so no output lands in the submodule [confirmed from code]. |

**Import strategy** (as built): `python install.py` (SETUP.md) installs the root
`requirements.txt`, which installs X-CPS editable (`-e external/xcps-shared`, with its
dependencies), `-e conversation_memory` and the emotion and speech packages into one environment.
The editable install writes `src/xcps.egg-info/` inside the submodule, and study-scene runs write
its `outputs/<scene>/`. The submodule's own `.gitignore` ignores both, so its `git status` stays
clean. The nuPlan drives' outputs go to `conversation_memory/outputs/<drive>/`
(`xtalk.runner.scene_dirs`). A share overlay with `XCPS_SHARE_ROOT` (e.g. `build/xcps-share/`) would
keep every output out of the submodule, but it is not used.

The plan was one package with the layout below. It was not built under that name: the code lives
in three folders (`integration/`, `conversation_memory/`, `emotion_classifier/`) joined by
`sys.path` (`integration/session.py`; see `integration/README.md`). Planned:

```
xcps_conversation/
  drive.py        # DriveSequence: global clock over one or more scenes
  live_context.py # LiveSceneContext: SceneContext over a growing frame range
  memory.py       # ConversationMemory: turns, entities, coreference
  emotion.py      # EmotionEstimator + override
  driving_ctx.py  # DrivingContextDetector: events from tracks
  styled_llm.py   # StyledClient(LLMClient): style + memory + streaming + timing
  fast_path.py    # provisional answers from scene data, no LLM
  answer.py       # orchestration: ack → provisional → full → staleness check
  proactive.py    # event → unprompted explanation
  grounding.py    # evidence → citation chips with frame links
```

Where each planned module ended up:

| Planned | Built as |
|---|---|
| `drive.py` | `integration/drives.py`, over single long nuPlan drives (nu_01 ... nu_04) instead of stitched segments; mock D's page keeps the segment clock for the scripted drive |
| `live_context.py` | not built (precomputed drives) |
| `memory.py` | `conversation_memory/src/xtalk/memory/` (`state.py`, `resolve.py`, `context.py`, `snapshot.py`) |
| `emotion.py` | `emotion_classifier/speech/estimator.py` (`EmotionEstimator`, §2a), next to the classifier and HMM it wraps |
| `driving_ctx.py` | `integration/drives.py` (`detect_events`, `light_events`) |
| `styled_llm.py` | `integration/styled_llm.py` (`StyledClient`) |
| `fast_path.py` | the quick answer in `mocks/mock-d-data/live-backend.js` |
| `answer.py` | `integration/session.py` + `integration/answer.py` (acknowledgement, streamed answer) |
| `proactive.py` | the one-line event offers from `integration/drives.py`, shown by mock D |
| `grounding.py` | the evidence in `Session`'s replies, shown in mock D's Explain drawer |

Not in the plan: `integration/live_server.py` and `emotion_server.py` (the servers behind mock D),
`setup_drives.py`, `setup_map.py`, `traffic_lights.py`, `local_llm.py`, `precompute.py`,
`evaluate.py`, `make_bundles.py`, and the root `start.py`, `install.py` and `SETUP.md`.

---

## 1. Conversation memory

**Goal.** Follow-ups such as "why did it do that again?" or "is that the same car?" resolve to the
right road user, ego action and moment.

**How, without modifying X-CPS.**

1. `memory.py` keeps a list of turns: global time asked, segment + local frame, question text, our
   classification, the resolved `agent_id`, the ego action explained, the answer summary, and the
   evidence chips. It also keeps an entity table: `agent_id` → descriptions used so far ("the car
   crossing ahead", "the blue car"), first/last time mentioned, last relative position.
2. Before calling X-CPS, a resolver rewrites the follow-up into a self-contained question and sets
   `Question.agent_id` and `time_s`:
   - pronouns/definite references ("it", "that car", "the same car") → most recent salient entity
     (recency + event salience);
   - "again" / "that" for an action → the last explained ego action and its frame;
   - "the same car?" → compare `agent_id` of the current candidate (from
     `src/xcps/explain/query/spatial.py` `agent_features` at the current frame) with the remembered
     one; the answer is a fact from the track ids, so it needs no LLM.
3. The resolved `Question` goes into `explain_xcps(..., classification=..., key_info=...)`; with
   `agent_id` set, `question_grounding` calls `ground_agent` instead of re-parsing words
   [confirmed from code].
4. A compact memory summary (last 3 turns, entity table) is added as an extra system message by
   `StyledClient` (§2), so the answer can say "the same car as before".

**Needs a workaround?** No for resolution. **Partly** for wording: X-CPS templates have a single
`{user_query}` slot and no history slot (`prompts/type_c_why_action_prompt_template.txt`)
[confirmed from code]. Workaround: the extra system message from `StyledClient` (C/D/E prompts are
sent as one user message, so a leading system message is additive; for A/B the client merges it
with X-CPS's own system message) [inferred].

## 2. Emotion detection and adaptation

**Detection** (`emotion.py`), fully ours:

- Input: the question text, and for a spoken question also the voice (§2a). Output: `{state: calm |
  curious | anxious | confused, confidence, reason}`.
- v0: lexical rules (exclamation and repeated "?", safety words "hit", "crash", "safe", "scared",
  "too close"; curiosity cues "how does", "what data", "planner", "why exactly"; confusion cues
  "I don't get", "what does that mean", "huh", repeated question); confidence from rule agreement;
  the reason names the matched cues.
- v1: the same labels from a small classifier or one cheap LLM call that also classifies the
  question category (replacing X-CPS's `classify` + `extract_key_info` calls, which we then pass in
  through `classification=`/`key_info=`) [inferred].
- Override: the passenger can pin a state; a pinned state wins over the estimate until cleared.
  Overrides are logged as labels for evaluating the estimator.

**Adaptation**: `StyledClient` (implements `LLMClient`, wraps `OpenAIClient` from
`src/xcps/explain/llm/client.py`) prepends a style directive:

| State | Directive |
|---|---|
| anxious | one short, steady sentence on what the car is doing to keep us clear; no numbers; never promise safety the facts do not show |
| curious | two or three plain sentences: what happened, why, and what the car was watching; one number at most |
| confused | one plain sentence, like explaining to a friend; no numbers, no technical words |
| calm | one short sentence, the way a person would say it ("Because the car in front stopped."); no numbers |

Safety constraint: style may change tone and length, never the facts; anxious answers must not
claim safety the evidence does not support (e.g. the planner ignoring a red light is stated, not
hidden).

**Needs a workaround?** **Yes, for answer format.** X-CPS's C/D/E templates hard-code a
3-paragraph, numbers-heavy structure ("Generate a natural 3-paragraph explanation following this
EXACT structure", `prompts/type_c_why_action_prompt_template.txt`) [confirmed from code]; a system
directive asking for one sentence fights that instruction. Least invasive options, in order:

1. **Reimplement the last stage only** (recommended): call X-CPS's evidence builders directly and
   render our own templates from the same compact evidence. For C: `cd_evidence(...)` and
   `minimal_input_why(...)` in `src/xcps/explain/answers/why.py`, then our prompt instead of
   `why_prompt`; for D: `minimal_input_why_not` in `why_not.py`. The evidence and grounding stay
   X-CPS's; only the prose instruction changes [inferred].
2. **Prompt overlay**: our share overlay (§0) may hold its own `prompts/` folder with same-named
   templates, since `render` reads `paths.prompts_dir()` = `<share root>/prompts`
   (`src/xcps/explain/llm/prompts.py`) [confirmed from code]. Works for any category without
   touching code, but must keep every placeholder name and silently diverges if the pin moves.
3. **Post-hoc restyle**: a second, short LLM call that rewrites X-CPS's answer for the state. No
   coupling, but adds 1-3 s and can drop facts.

## 2a. Speech input (built)

A passenger talks rather than types. The speech layer ends where a `Question(text=..., time_s=...,
agent_id=...)` is built, so X-CPS is untouched. Code: `emotion_classifier/speech/`; usage and results:
`emotion_classifier/README.md`, "Speech input".

1. **Capture.** Push-to-talk (matches the on-screen button of Waymo's own assistant, gives clean
   endpoints and speaker attribution). Audio is processed in memory and not stored.
2. **Two sensors in parallel** (`SpeechPipeline.process` → `SpeechTurn`):
   - `Transcriber`: local faster-whisper (`small.en`, int8, CPU; `base.en` for lower latency), word
     timestamps, Silero VAD, a driving-vocabulary prompt. The transcript becomes `Question.text`.
   - `ProsodyEstimator`: a pretrained speech-emotion model's vocal arousal, binned low / mid / high.
     **Default:** each rider is compared with their own first questions in the ride (no prerecorded
     voice sample): bins on arousal minus the mean of the rider's first two usable questions, with the
     first question counted at half weight against a population mean. Raw arousal levels shift between
     recording setups (with one model, neutral speech scores 0.43 on RAVDESS, 0.31 on CREMA-D and 0.27
     on JL-Corpus), so fixed raw cutoffs (`--raw`, `"baseline": false`) stay selectable but are not the default.
     Weakness: a rider already tense at the first questions sets a high baseline. Arousal only: audio
     valence re-reads the words.
3. **Fusion.** `EmotionEstimator.observe_speech(turn)` labels the transcript with the system's
   classifier (Kate's GPT-2 recipe retrained without helper cues, `saved_models/gpt2_plain`) and calls `HMM.update_multi({"speech_text": label,
   "audio": bin})`; each channel has its own sensor model (the classifier's confusion matrix measured on
   transcripts; for the voice, calm and anxious rows measured on open acted corpora by
   `speech/open_corpora.py`, curious and confused rows still assumed) and abstains when its input is
   unreliable. Typed questions keep the text channel and give the HMM the classifier's temperature-scaled
   probabilities instead of a label (emotion_classifier/README.md, "Typed questions: calibrated
   probabilities").
4. **Style.** The style directive (table above) is chosen by expected cost under the belief, not by
   its argmax: answering an anxious passenger at length costs 5× any other mismatch. `incongruent`
   flags words and voice that disagree; a tense voice adds a one-line cue to the directive ("the
   passenger's voice sounds tense; lead with the current safety fact"). The override still wins and is
   logged as a label for both channels.
5. **Timing.** The clock starts when the passenger stops talking: the transcript is ready after the
   recogniser (~1.7-2.1 s with `small.en` on a laptop CPU, ~0.5 s with `base.en`; the voice model runs
   alongside, and classifier + HMM + style add < 20 ms). The 0.2 s acknowledgement needs no transcript
   (fire it when the button is released); the provisional answer moves to ~2 s with `small.en`
   (~0.6 s with `base.en`).
   `SpeechTurn.words` carries word times on the drive clock: the memory resolver (§1) should set
   `time_s` from the referring word ("that car") or the speech onset, not the end of the utterance
   (at 10 m/s a 4 s question spans 40 m).

**Needs a workaround?** No; it only produces `Question.text` and the emotion estimate. **Follow-up:**
mock C's live mode is not built. Mock D is the working demo:
- `integration/emotion_server.py` records in the browser and sends the audio to
  `POST /api/emotion/speech` (recogniser, voice tension, HMM);
- `python start.py` (`integration/live_server.py`) adds answers streamed from `Session`.

The emotion dashboard's HMM page (`POST /api/speech/step`) still works.

## 3. Driving-context adaptation

**Detection** (`driving_ctx.py`), ours, reading X-CPS data through `SceneContext`
(`ego_state`, `ego_history`, `agent_state`, `agent_history`, `agent_prediction`,
`red_light_probability`, `ego_plan` in `src/xcps/explain/context.py`):

| Event | Rule (v0) |
|---|---|
| hard braking | ego longitudinal acceleration (differenced from `vx, vy` over 0.3 s; the format has no acceleration field) < −3 m/s² |
| lead slowing | the same-lane agent ahead (`spatial.agent_features`: lateral offset < `SAME_LANE_M` 2.0 m, in front) decelerates < −1.5 m/s² or time-gap < 1.5 s |
| cut-in | an agent's lateral offset crosses from adjacent-lane band (2-6 m) into same-lane band ahead within 25 m |
| crossing traffic | an agent ahead with velocity component across the ego heading > 3 m/s and predicted path intersecting the ego plan corridor |
| red light | `traffic_light_command == "red"` or `red_light_probability > 0.5` (both are shown separately) |
| cruising | none of the above for ≥ 3 s |

**Adaptation**: an active event caps the answer at one sentence and moves it ahead of the queue;
cruising allows the state-appropriate length. Context and emotion combine as `min(length)`: an
anxious passenger during cruising still gets two sentences; a curious one during a cut-in gets one
sentence plus "more after this" with the full answer deferred until the event clears.

**Needs a workaround?** No for detection. **Data gap**: X-CPS scenes carry no map or lanes
(`docs/data_format.md`; lanes are approximated by lateral offset in `src/xcps/explain/query/spatial.py`)
and the shipped study scenes contain no braking or cut-in (`docs/REPO_NOTES.md` §2). Built:
- **Real driving events.** The nuPlan drives nu_01-nu_04 (`xtalk nuplan convert`,
  `integration/setup_drives.py`) supply them, and `integration/drives.py` (`detect_events`) finds
  them with the offset-band rules above.
- **Map and lights in mock D.** It draws nuPlan's Las Vegas HD map (`integration/setup_map.py`) and
  the recorded traffic lights (`integration/traffic_lights.py`).
- **X-CPS itself still sees no map.** The scripted drive keeps its synthetic cut-in scene.

## 4. Grounding

**How.** Every `ExplanationResult` carries the evidence its prompt was built from
(`evidence`, `evidence_minimal`) and the question's frame (`meta`, the grounding artifact
`grounding.json`) [confirmed from code]. `grounding.py` flattens that into chips:

- planner decision → "ego 9.9 → 9.9 m/s, heading 177.4°" (from the C planner summary in
  `why.py` `_planner_summary`);
- top features → "ego heading t−2 (SHAP 2.10)" (from `backtrack` chains);
- grounded agent → "agent 2, 28.8 m behind-left, 12.0 m/s" (from `spatial.agent_features`);
- detector → "red p = 0.50 @ 9.0 s" (`red_light_probability`).

Each chip stores `(segment, frame)`; clicking it seeks the replay. Fast-path (provisional) answers
produce chips directly from `SceneContext` reads.

**Needs a workaround?** **Minor.** X-CPS does not link sentences of the answer to evidence items;
it only returns the evidence set. Workaround: show the evidence list per answer (as the mocks do);
optionally ask the model (through our own template, §2 option 1) to emit chip ids inline [inferred].

## 5. Proactive explanations

**How.** `proactive.py` subscribes to `driving_ctx.py` events. On an event it:

1. immediately emits a one-line template explanation from scene data (fast path, no LLM), e.g.
   "Vehicle crossing 60 m ahead; it clears our lane in under a second, keeping 9.7 m/s";
2. optionally schedules a full X-CPS C question at the event frame, built as
   `Question(id, text="Why did the ego <action> at <t> s?", category="C",
   subcategory="WHY_ACTION", time_s=t, agent_id=<event agent>)` and run through `explain_xcps`;
   the result is offered as "more detail" rather than pushed;
3. rate-limits (one proactive message per 8 s, never during an active passenger question) and
   records the event in memory, so "why did it do that?" right after resolves to the event.

**Needs a workaround?** No; it uses public functions. Proactive content for the red-light case
must say that the planner does not read the light (`configs/system/av_stack.yaml`).

## 6. Latency handling and the moving car

**How.**

1. `answer.py` runs each X-CPS call in a worker process (KernelSHAP is CPU-bound and blocking).
2. Instant acknowledgement + provisional answer from `fast_path.py` (scene reads only, < 100 ms).
3. `StyledClient` streams the final GPT-4o call (`stream=True` on the OpenAI SDK) and forwards
   tokens to the UI, while still returning the full string to X-CPS as the protocol requires.
4. Speculative attribution: a `DefaultModels` subclass precomputes `attribution(ctx, frame)` for
   frames where events start, so a later C/D question at that frame skips KernelSHAP
   (`DefaultModels.attribution` already caches per context, frame and settings) [confirmed from
   code that the cache exists; benefit inferred].
5. Staleness check when the full answer arrives: compare the driving context at ask time and now
   (event started/ended, lead vehicle changed, speed change > 2 m/s, segment change). If changed,
   show "things changed since you asked" with a one-line update from the fast path; the original
   answer stays attached to the moment it was asked about.
6. Timing: wrap `explain_xcps` and override `DefaultModels.attribute` in the subclass to time
   attribution separately; log per-stage latency for the console.

**Needs a workaround?** **Yes, two.**

- *No cancellation*: `explain_xcps` and KernelSHAP have no cancel hook [confirmed from code].
  Workaround: run each answer in its own process and terminate it when superseded.
- *No streaming*: `OpenAIClient.complete` returns the full text [confirmed from code]. Workaround:
  our streaming `LLMClient` implementation (same protocol), no X-CPS change.

## 7. Longer scenes / continuous drive

**How.**

- **Replay of several scenes** (what the mocks do): `drive.py` maps a global clock to
  `(segment, local frame)` and opens one `SceneContext` per segment with `open_context(scene_dir,
  "default", outputs_dir=...)`. Questions are answered against the segment's own context. Segment
  boundaries are discontinuous (positions jump), so the UI labels the drive as simulated.
- **One long continuous scene**: the scene format allows any `num_frames` (`validate_scene_dict`
  only requires ≥ 1) [confirmed from code]. Built:
  - `xtalk nuplan convert` (`conversation_memory/src/xtalk/nuplan.py`) turns nuPlan-mini logs into
    1-3 min `scene.json` files. X-CPS's `tools/dev/import_training_corpus.py` needs the legacy
    archive, which is not shipped.
  - `integration/setup_drives.py` builds nu_01 ... nu_04 and runs X-CPS's predictor and planner
    into `conversation_memory/outputs/<drive>/`. Live mock D plays one such drive at a time.
- **Live/online**: `ModelDrivenContext` reads precomputed outputs and "never runs a model"
  (`src/xcps/explain/context.py`) [confirmed from code].

**Needs a workaround?** **Yes, for online operation.** Workaround: `live_context.py` implements the
`SceneContext` protocol (or subclasses `ModelDrivenContext`) over a growing buffer, calling
`xcps.inference.run.run_predictor`/`run_planner` per new frame and exposing only frames ≤ now.
Study-compat mode remains limited to the three study scenes (it needs `study_inputs.json`).

## 8. Pause vs keep driving (study condition)

Pausing is a property of our replay clock (`drive.py`), not of X-CPS: the clock stops while an
answer is pending. Keep-driving advances the clock and relies on §6 staleness handling. Both modes
call X-CPS identically, so the comparison isolates the interaction effect.

## 9. Summary of features that need a workaround

| Feature | Blocker in X-CPS | Least invasive workaround |
|---|---|---|
| Emotion/context-specific answer length and tone | C/D/E templates hard-code a 3-paragraph format | Reimplement only the prompt stage in our repo on top of `cd_evidence` / `minimal_input_why` / `minimal_input_why_not`; fallback: prompt overlay via `XCPS_SHARE_ROOT` |
| Conversation memory in the answer text | Templates have no history slot | Resolve references before calling (`Question.agent_id`), add memory as a system message through our `StyledClient` |
| Streaming partial answers | `OpenAIClient.complete` is blocking | Own streaming `LLMClient` |
| Cancelling stale answers | No cancel hook in attribution/answers | One worker process per answer, terminate on supersede |
| Online / continuous driving | `ModelDrivenContext` needs precomputed outputs | Own `SceneContext` implementation over a growing buffer |
| Long drives | Shipped scenes are 12.4 s | Own nuPlan → `scene.json` converter (built: `xtalk nuplan convert`, `integration/setup_drives.py`); segment sequencing for the scripted drive |
| Writing outputs outside the submodule | Outputs go to `<share root>/outputs` | Share overlay + `XCPS_SHARE_ROOT` (not used: the drives write to `conversation_memory/outputs/`; the study scenes still write to the submodule's git-ignored `outputs/`) |
| Cut-in / braking context | No map; no such events in the data | Offset-band heuristics over the converted nuPlan drives (`integration/drives.py`); the HD map is drawn in mock D only |

No feature requires forking or editing X-CPS.
