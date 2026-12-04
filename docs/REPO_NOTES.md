# X-CPS repository notes

Notes on the pinned X-CPS dependency at `external/xcps-shared`, commit
`6d4e683b93ebade4c7dfacb6bbaffd6ea043ceb3` (the only commit on its `main`, message
"xcps share release").

Every claim names the file (and function where relevant) it comes from. Paths are relative to
`external/xcps-shared/`. Tags:

- **[confirmed from code]**: read directly in source, config or data files of the pinned commit
  (including running read-only Python over the shipped JSON scene files).
- **[inferred]**: a conclusion drawn from code or documentation that was not executed or measured,
  or a statement that appears only in the prose docs (`README.md`, `docs/*.md`) and was not
  traced into source.

Nothing in X-CPS was installed, run or modified. No LLM was called.

---

## 0. Verdict on the four "known" facts

| Known fact | Verdict | Evidence |
|---|---|---|
| Runs on short (~12 s) driving scenes | **Confirmed, with detail.** Each study scene is 124 frames at 0.1 s = **12.4 s**, plus a 20-frame (2 s) history pad before frame 0, so each track array has 144 entries. | `data/scenes/*/scene.json` fields `num_frames: 124`, `dt_s: 0.1`, `history_pad: 20` [confirmed from code]; `docs/data_format.md` "Frames and the history pad". Training scenes are 124 or 144 frames (12.4 or 14.4 s) (`docs/data_format.md` "Training corpus") [inferred]. |
| Planner trained on a small set of nuPlan scenes | **Confirmed, and smaller than "a small set" suggests.** The shipped planner was trained on **10 nuPlan-mini scenes, frames 0-19 of each = 200 windows**, 50 epochs. The whole training corpus is 34 nuPlan-mini scenes (26 train / 4 val / 4 test). | `configs/train/planner.yaml` (`split: reference_train`, `frames: [0, 20]`, `epochs: 50`) [confirmed from code]; `data/training/splits/reference_train.txt` has 10 lines, `data/training/scenes/` has 34 files [confirmed from code]. **Correction:** the three study scenes are *not* raw nuPlan; they are edits of one nuPlan-mini recording (log `2021.06.28.16.29.11_veh-38_03263_03766`) moved into CARLA Town06 coordinates, with vehicles removed, paths replaced and some paths regenerated in CARLA (`data/scenes/*/scene.json` → `provenance.edits`) [confirmed from code]. |
| Uses GPT-4o | **Confirmed.** Every LLM call goes through the OpenAI Chat Completions API with `model: gpt-4o`. Two settings blocks: question reading at temperature 0.0, answer writing at temperature 0.7, both `max_tokens: 2000`. The model name is a YAML value, not hard-coded. | `configs/explain/xcps.yaml` (`query`, `explanation` blocks), `configs/explain/gpt4o_only.yaml`; `src/xcps/explain/llm/client.py` `OpenAIClient.complete` calls `chat.completions.create(model=..., temperature=..., max_tokens=...)` [confirmed from code]. |
| ~20 s to compute each answer | **Plausible but not recorded anywhere in the repo; depends on question type.** The code has no timing instrumentation. The README states that default mode answering all 26 study questions with all three methods takes "about 10 minutes of computation", with importance scores (KernelSHAP) taking most of it; that is ≈23 s per question for three methods with the attribution shared. Category C/D/E answers pay for KernelSHAP (plus replanning for E); category A/B answers do not, so they should be much faster (one to three GPT-4o calls). | `README.md` §5 "Ask in default mode" [inferred]; `src/xcps/explain/methods/xcps.py` `_answer` (attribution only for C/D/E), `DefaultModels.attribution` [confirmed from code]; no `time`/`perf_counter`/latency code anywhere under `src/` (grep) [confirmed from code]. Timestamps of the recorded GPT-4o-only baseline runs are 2-5 s apart (`results/reference/README.md` run ids like `20251110_152853_…`, `20251110_152856_…`), consistent with a few seconds per GPT-4o call [inferred]. |

---

## 1. What the system does end to end

1. **Scene.** A recorded drive (`scene.json`): ego track, other road users' tracks, the commanded
   traffic-light state, provenance. Observations only [confirmed from code]
   (`src/xcps/data/schema.py` `Scene`, `Track`, `Agent`; `src/xcps/data/io.py` `load_scene`).
2. **Driving stack (three learned models)** [confirmed from code]:
   - Traffic-light detector: YOLO11n fine-tune scoring the front-camera image for "red"
     (`src/xcps/models/traffic_light.py`; `configs/models/traffic_light.yaml`;
     `checkpoints/traffic_light/yolo11n_traffic_light.pt`).
   - Predictor: per-agent forecast of the next 5 positions (0.5 s) from 20 frames of history,
     one model for vehicles and one for pedestrians (`src/xcps/models/predictor.py`;
     `checkpoints/predictor/vehicle.pth`, `pedestrian.pth`).
   - Planner: LSTM ego encoder + attention over up to 19 agents + GRU decoder, outputs the ego's
     next 5 positions (0.5 s) (`src/xcps/models/planner.py` module docstring;
     `checkpoints/planner/planner_5d.pt`).
   - **The planner has no traffic-light input.** Its inputs are ego history, agent history and
     agent forecasts only (`configs/system/av_stack.yaml`; `src/xcps/data/windows.py`
     `planner_input`) [confirmed from code]. The ego therefore never reacts to a red light; the
     study's `red_light` scene shows exactly this.
3. **Offline inference** writes per-frame model outputs under `outputs/<scene>/`
   (`src/xcps/inference/run.py` `run_predictor`, `run_planner`, `run_detector`;
   `src/xcps/inference/outputs.py` `save_outputs`) [confirmed from code].
4. **Explanation for one question at one time** (`src/xcps/explain/methods/xcps.py` `explain_xcps`)
   [confirmed from code]:
   1. classify the question into A–E (A info retrieval, B temporal, C why, D why-not, E what-if; F
      exists in the prompt but is rejected as unsupported) (`src/xcps/explain/query/classify.py`
      `classify`, `prompts/classify_question.txt`);
   2. extract key information and ground the referenced road user, e.g. "the vehicle behind" →
      agent 2 (`src/xcps/explain/query/key_info.py` `extract_key_info` / `parse_key_info`;
      `src/xcps/explain/query/grounding.py` `ground`, `ground_agent`;
      `src/xcps/explain/query/spatial.py`);
   3. for C/D/E: KernelSHAP attribution of the planner's 2,000 input numbers at that frame
      (`src/xcps/explain/attribution/planner_shap.py` `attribute_planner`), backtracking the top-5
      features through the stack description to build causal chains
      (`src/xcps/explain/system/backtrack.py` `backtrack`; `configs/system/av_stack.yaml`), rule
      checks on the values (`src/xcps/explain/evidence/rules.py`, `registry.py`); for E, edit the
      scene and replan (`src/xcps/explain/counterfactual/edits.py`, `replan.py`);
   4. render a category-specific prompt template from `prompts/` and send it to GPT-4o
      (`src/xcps/explain/answers/__init__.py` `answer_with_prompt`);
   5. return an `ExplanationResult` (evidence, compact evidence, prompt, messages, answer,
      artifacts, meta) and write it to `outputs/explanations/<mode>/<method>/<scene>/<question>/`
      (`src/xcps/explain/result.py`; `src/xcps/explain/pipeline.py` `write_result`).
5. **Two comparison methods**: GPT-4o-only (raw snapshot JSON + question) and TimeSHAP-only (top-5
   scores + bar chart, no prose) (`src/xcps/explain/methods/gpt4o_only.py`,
   `timeshap_only.py`) [confirmed from code].
6. **Two modes**: `default` (computes everything; live GPT-4o) and `study-compat` (reads the
   study's recorded inputs/steps and can replay recorded GPT-4o answers offline via
   `ReplayClient`) (`src/xcps/explain/pipeline.py` module docstring, `run_explanations`)
   [confirmed from code].

Every answer is **one-shot and stateless**: a question is a `Question(id, text, category,
subcategory, time_s, prompt_revision, agent_id)` (`src/xcps/explain/question.py`) with no field for
previous turns, and every prompt template takes one `{user_query}` [confirmed from code]. There
is no conversation memory, no streaming and no notion of the scene advancing while an answer is
being computed.

---

## 2. Scene format

Source: `docs/data_format.md`, validated by `src/xcps/data/io.py` `validate_scene_dict`; Python
objects in `src/xcps/data/schema.py`.

### Files per scene (`data/scenes/<scene>/`) [confirmed from code]

| File | Content |
|---|---|
| `scene.json` | Tracks + light command + provenance (≈27 KB for `red_light`). |
| `queries.json` | Study questions: `id`, `text`, `category`, `subcategory`, `time_s`, `agent_id`, `reference`, optional `prompt_revision`. 8 / 10 / 8 questions for `multi_vehicle` / `crossing_vehicle` / `red_light`. |
| `study_inputs.json` (`.json.gz` for `multi_vehicle`) | The legacy per-frame model windows and outputs the study recorded (planner input/output per frame, predictor windows, detector scores). |
| `camera/front/000.jpg … 123.jpg` | One 1280×720 front-camera JPEG per frame. |

All data is stored as regular git blobs; **no Git LFS** (no `.gitattributes`; `git lfs ls-files`
is empty) [confirmed from code]. The three study scenes are loaded directly by the mocks.

### `scene.json` fields [confirmed from code]

`schema_version` ("2.0"), `scene_id`, `description`, `dt_s` (0.1), `num_frames` (124),
`history_pad` (20), `coordinate_frame` (`carla_town06` for study scenes, `local` for training
scenes), `ego` (track), `agents` (list of `{id, type: vehicle|pedestrian, camera:
front_camera|left_camera|right_camera|rear_camera, token, track}`), `traffic_light_command`
(`null` or one of `red|green|unknown` per frame), `provenance` (`source`, `edits`,
`corrections`). A track is columns `x, y` (m), `heading` (deg, 0 = +x, CCW), `vx, vy` (m/s), and
`valid` (bool), each of length `history_pad + num_frames` = 144.

### Frame rate and length [confirmed from code]

10 Hz (`dt_s: 0.1`), 124 frames = 12.4 s per study scene, plus 20 history frames (2 s).

### The three study scenes [confirmed from code, via read-only parsing of `scene.json`]

| Scene | Agents | What happens |
|---|---|---|
| `multi_vehicle` | 12 vehicles, all on `front_camera` | Ego cruises at ~9.6-10.1 m/s along −x; a lead vehicle (agent 7) stays ~15-19 m ahead in the ego's lane; agent 3 overtakes on the left (~7 m lateral) around 7-8 s; agent 2 (behind) turns away at the end. Light command `unknown` throughout. |
| `crossing_vehicle` | 3 vehicles (10, 11 front camera; 2 left camera) | Agent 2 crosses the road ~60 m ahead at ~10-12 m/s from frame 0; ego keeps ~10 m/s. Light command `red` from frame 30 (3.0 s). |
| `red_light` | 1 vehicle (agent 2, behind-left) | Light command `red` from 3.0 s; ego keeps ~10 m/s and never slows. |

**The ego never brakes, swerves or stops in any study scene** (speed stays 9.5-10.1 m/s after
the first second) [confirmed from code]. There is no cut-in and no hard-braking event in the
shipped data.

---

## 3. Data available at each timestep

| Data | Where | Notes |
|---|---|---|
| Ego state (x, y, heading, vx, vy) | `scene.json` `ego`; `SceneContext.ego_state(frame)`, `ego_history(frame)` (`src/xcps/explain/context.py`) | [confirmed from code]. No acceleration field; acceleration must be differenced from velocity [confirmed from code]. |
| Other agents' state, type, camera group | `scene.json` `agents`; `SceneContext.agents()`, `agent_state`, `agent_history` | [confirmed from code]. No bounding boxes/sizes, no class beyond vehicle/pedestrian. |
| Predictor forecast (5 × (x, y), 0.5 s) | `outputs/<scene>/predictor.json` (default) or `study_inputs` (study-compat); `SceneContext.agent_prediction(id, frame)` | [confirmed from code]. Only from frame 20 − `history_pad` on. |
| Planner trajectory (5 × (x, y), 0.5 s) | `outputs/<scene>/planner.json` or `study_inputs` `planner_module.ego_agent.<frame>.output.suggested_route_for_ego`; `SceneContext.ego_plan(frame)` | [confirmed from code]. 0.5 s horizon only. |
| Planner input window (2,000 numbers) | `SceneContext.planner_input(frame)`; `src/xcps/inference/run.py` `model_planner_input` | [confirmed from code]. Model frame, re-anchored to the ego at f−1. |
| Traffic light: commanded state | `scene.json` `traffic_light_command` | Ground truth, not perception [confirmed from code]. |
| Traffic light: perception | `SceneContext.red_light_probability(frame)`, `traffic_light_window(frame)` | Detector red score; the module's "forecast" is the current score repeated 5 times (`ModelDrivenContext.traffic_light_window` docstring) [confirmed from code]. |
| Front camera image | `camera/front/NNN.jpg`; `SceneContext.camera_image` | Front only [confirmed from code]. |
| Map / lanes / route / goal | **Not present.** Lane membership is approximated by lateral offset thresholds (`SAME_LANE_M = 2.0`, `ADJACENT_LANE_M = 6.0` in `src/xcps/explain/query/spatial.py`) | [confirmed from code]. |
| Passenger state, cabin sensors | **Not present** | [confirmed from code]. |

Recorded detector scores (`study_inputs` `general_data.traffic_light.status` ==
`traffic_light_classifier_module.traffic_light.<f>.output[0]`, identical for all 124 frames of
`red_light`) [confirmed from code]: in `red_light` the red score first exceeds 0.5 at frame 90
(9.0 s, 0.504), six seconds after the command turned red; in `crossing_vehicle` it is 0.0 at every
frame despite the red command from 3.0 s; in `multi_vehicle` it exceeds 0.5 at frames 84 and
106+ (peak 0.849) although the command is `unknown` throughout.

---

## 4. How a question becomes an answer

### Prompt construction [confirmed from code]

- Templates are plain `str.format` files in `prompts/` (54 files), rendered by
  `src/xcps/explain/llm/prompts.py` `render`; `wrap_prompt(kind, prompt)` builds the chat
  messages. A and B answers get a system message (`prompts/info_retrieval_system.txt`,
  `prompts/temporal_behavior_system.txt`); C, D, E are sent as a single user message
  (`KIND_WRAPPING`).
- Per category: `src/xcps/explain/answers/info_retrieval.py` `info_retrieval_prompt`,
  `temporal.py` `temporal_prompt`, `why.py` `why_prompt` (templates
  `type_c_why_action_prompt_template.txt`, `type_c_agent_influence_prompt_template.txt`,
  `type_c_failure_diagnosis_prompt_template.txt`), `why_not.py` `why_not_prompt`
  (`why_not.txt`), `what_if.py` (`type_e_*`).
- The C template demands a fixed 3-paragraph answer ("Planner decision and reasoning", "Predictor
  assessment", "Sensor observations") with specific numbers
  (`prompts/type_c_why_action_prompt_template.txt`). Recorded answers are ~250-300 words
  (`results/reference/xcps/red_light/c_why_action/05_final_explanation.txt`).

### What data goes to the LLM [confirmed from code]

Not raw tracks. For C/D the prompt carries compact JSON sections built from the evidence
(`src/xcps/explain/answers/why.py` `minimal_input_why`, `json_sections`, `compact_input`): the
planner decision summary (ego state change), the predictor forecast of the grounded/top agent,
and the top SHAP features with their causal chains and rule verdicts
(`src/xcps/explain/evidence/llm_input.py` `build_llm_input`, `src/xcps/explain/evidence/chains.py`).
The full evidence is kept in `ExplanationResult.evidence` and the compact form in
`evidence_minimal`. The GPT-4o-only baseline instead sends a raw JSON snapshot of the frame
(`src/xcps/explain/methods/gpt4o_only.py` `snapshot`, `user_message`).

### Which model [confirmed from code]

`gpt-4o` through `OpenAIClient` (`src/xcps/explain/llm/client.py`). `LLMClient` is a one-method
`Protocol` (`complete(messages, *, model, temperature, max_tokens) -> str`); `ReplayClient` and
`RecordingClient` implement it. This protocol is the main seam for extension (see
`docs/INTEGRATION.md`).

### LLM calls per answer [confirmed from code]

- Study question in default mode: 1 call (the answer); the category and agent come from
  `queries.json`.
- Free-text `--ask` question: 2 query calls (`classify`, `extract_key_info`, the latter retried up
  to 3 times on unparseable JSON) + 1 answer call (`src/xcps/explain/pipeline.py`
  `ask_question`).

### Where latency comes from [inferred from code structure; nothing is timed in the repo]

1. **KernelSHAP attribution** for C/D/E: variance and sensitivity pre-selection, then
   `shap.KernelExplainer` with `nsamples: 150` coalitions over up to 200 background windows, all
   running the planner on CPU (`configs/explain/xcps.yaml` `attribution`;
   `src/xcps/explain/attribution/planner_shap.py`). The README says this dominates.
2. **Predictor attribution** when a chain runs through a forecast (`attribute_predictor`).
3. **Counterfactual replanning** for E (`src/xcps/explain/counterfactual/replan.py`).
4. **Sequential GPT-4o calls**: up to 3 for `--ask` (classify → key info → answer), with the
   answer capped at 2,000 tokens and the C template asking for three paragraphs.
5. Model loading (`DefaultModels.load`) once per run.

Nothing is streamed: `OpenAIClient.complete` returns the full text [confirmed from code].

---

## 5. Entry points, packaging and importability

- **Packaged:** yes. `pyproject.toml` declares package `xcps` (setuptools, `src/` layout,
  `requires-python >= 3.10`) with console script `xcps = "xcps.cli:main"` [confirmed from code].
  Dependencies: torch, numpy, shap, ultralytics, opencv-python-headless, openai, matplotlib,
  imageio(+ffmpeg), pyyaml, python-dotenv; extras `dev` (pytest) and `carla` (`carla==0.9.15`)
  [confirmed from code]. Pinned requirement files in `requirements/` [confirmed from code].
- **CLI subcommands:** `xcps scene`, `viz`, `run`, `explain`, `train`, `carla`
  (`src/xcps/cli.py` `main`); `explain` flags include `--scene`, `--method`, `--mode`,
  `--llm live|replay`, `--question`, `--ask`, `--time`, `--edited-scene` [confirmed from code].
- **Shell scripts:** `scripts/01_setup.sh` … `05_train.sh` [confirmed from code].
- **Data location:** `src/xcps/paths.py` finds the "share root" (the folder holding `data/`,
  `checkpoints/`, `configs/`, `prompts/`, `results/`) from the package's own location, so it only
  works from an editable install or a source checkout; `XCPS_SHARE_ROOT` overrides it. Outputs go
  to `<share root>/outputs/` [confirmed from code].
- **Python API worth calling** [confirmed from code]: `xcps.data.io.load_scene`;
  `xcps.explain.context.open_context(scene_dir, mode, outputs_dir=None)`;
  `xcps.explain.pipeline.ask_question`, `explain_question`, `run_explanations`, `write_result`;
  `xcps.explain.methods.xcps.explain_xcps`, `DefaultModels`;
  `xcps.explain.answers.why.answer_why`, `why_not.answer_why_not`, `what_if`,
  `info_retrieval.answer_info_retrieval`, `temporal.answer_temporal`;
  `xcps.explain.query.grounding.ground`; `xcps.explain.query.spatial.agent_features`;
  `xcps.inference.run.run_planner`, `run_predictor`, `run_detector`.

**How this repo imports it without modifying the submodule** (as built):
- **The install.** `python install.py` (SETUP.md) installs the root `requirements.txt` into the
  project's conda env or venv. That file installs X-CPS editable (`-e external/xcps-shared`, with
  its dependencies) and `-e conversation_memory`.
- **What lands in the submodule.** The editable install writes `src/xcps.egg-info/`, and
  study-scene runs write `outputs/<scene>/`. The submodule's `.gitignore` ignores both, so its
  `git status` stays clean; the tracked files are never touched.
- **The nuPlan drives** write their outputs to `conversation_memory/outputs/<drive>/`
  (`xtalk.runner.scene_dirs`).
- **The unused alternative.** It keeps every output out of the submodule: put
  `external/xcps-shared/src` on `PYTHONPATH`, and point `XCPS_SHARE_ROOT` at a **share overlay** in
  our repo (e.g. `build/xcps-share/`). The overlay holds symlinks to the submodule's `data/`,
  `checkpoints/`, `configs/`, `prompts/`, `results/`, plus our own writable `outputs/`
  (`src/xcps/paths.py` `share_root` accepts any folder). It is not used.

Tests: `tests/` runs offline on CPU without an API key (`README.md` §1) [inferred, not run].

---

## 6. License and attribution

- **No license file** at the pinned commit (no `LICENSE*`, no `license` field in
  `pyproject.toml`) [confirmed from code]. Default copyright applies; reuse beyond this private
  collaboration needs the authors' permission.
- **No paper title, author list or citation** appears anywhere in the repo (grep of `README.md`,
  `docs/`, `pyproject.toml`, `src/` for paper/arxiv/cite/bibtex/author) [confirmed from code]. The
  citation, from the authors: He, Deng, An and Ma, "X-CPS: A Top-Down Hierarchical Framework for
  Explaining Learning-enabled Cyber-Physical Systems", FMSys 2026, pp. 67-72,
  doi:10.1109/FMSys72110.2026.00020 (BibTeX in the top-level README, "Attribution").

---

## 7. Things that were surprising

1. The planner has no traffic-light input, so in `red_light` and `crossing_vehicle` the ego runs
   the red light at ~10 m/s; the study's recorded answers explain the kept speed through ego
   heading and agent features (`README.md` §1; `results/reference/xcps/red_light/e_traffic_light/05_final_explanation.txt`)
   [confirmed from code].
2. The detector's recorded red score in `crossing_vehicle` is 0.0 at every frame even though the
   commanded light is red from 3.0 s, while in `multi_vehicle` (command `unknown`) it peaks at
   0.849 [confirmed from code].
3. The ego never brakes in any study scene; there is no cut-in or hard-braking data
   [confirmed from code].
4. Planner and predictor horizons are only 0.5 s (5 steps at 0.1 s) [confirmed from code], so the
   "plan" that grounds an answer covers half a second.
5. Spatial labels in the study questions do not always match the stored geometry. In
   `crossing_vehicle`, agent 11 is called "Agent on the right" (`queries.json`
   `c_agent_influence`), but in `scene.json` it is ~15 m *behind* the ego (ego moves along −x;
   agent 11 has larger x) with under 1 m lateral offset; default mode measures sides from
   positions and heading, study-compat reads the study's recorded `relative_position`
   (`src/xcps/explain/query/spatial.py` docstring). The front-camera JPEGs show vehicles ahead.
   Which convention is right was not resolved [inferred].
6. The `multi_vehicle` ego path was replaced by a synthetic constant-speed path because the
   recorded ego barely moved (~0.2 m/s) (`data/scenes/multi_vehicle/scene.json`
   `provenance.edits`) [confirmed from code].
7. The legacy study files had velocities "copied without rotation" when moved into Town06
   (`provenance.edits`); the format converter detected this and replaced them by position
   differences, logged in `provenance.corrections` (e.g. `ego`/`velocity`/`[0, 123]` in
   `multi_vehicle` and `crossing_vehicle`) (`src/xcps/data/corrections.py` `correct_kinematics`)
   [confirmed from code]. The `red_light` ego path is `multi_vehicle`'s ego path delayed by one
   frame and shifted by (0.336, 0.547) m, although the edit note calls it "replanned by the
   planner after the traffic-light change", and "all lights forced red" switched 19 lights of the
   CARLA scene at 3.0 s [confirmed from code].
8. The recorded answer to `crossing_vehicle/d_why_not_action` ("why ego doesn't slow down" for
   the vehicle crossing ahead at 3 s) is grounded to agent 2
   (`results/reference/xcps/crossing_vehicle/d_why_not_action/02_referential_grounding.json`) but
   describes a vehicle "heading 178.4°, ~10.6 m/s, ~35 m ahead" and the ego "heading 89.5° (east)"
   (`05_final_explanation.txt`). Agent 2's stored track crosses at heading ~90° in Town06 (0° in the
   model frame), and the ego heading of 89.5° is the model-frame value, so the recorded evidence
   mixes frames and does not describe the crossing vehicle [inferred].
9. No timing, no streaming, no conversation state and no latency measurement anywhere in the code
   [confirmed from code].
