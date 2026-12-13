# Held-out kit

For writing held-out conversations (see `../HELD_OUT_GUIDE.md`) with an LLM's help, then checking
them by hand.

| File | What it is |
|---|---|
| `study_questions.json` | the 26 real questions from the X-CPS user study, by scene (gold agent and time where the study recorded them) |
| `scene_facts/<scene>.md` | what is where, from the car's point of view: every 0.5 s for the study scenes (all road users), every 2 s for the nuPlan drives (nearest 8 within 60 m) |
| `PROMPT.md` | the prompt to give Claude or Gemini, one scene per chat |
| `check.py` | checks the result and prints each turn next to the facts at its moment, for review |
| `make_kit.py` | rebuilds `scene_facts/` and `study_questions.json` |
| `ready/<scene>.txt` | `PROMPT.md` with its slots filled, per scene: what the independent test set was drafted from |

Steps (done once; the result is `../independent_test.json`):
1. Fill `PROMPT.md`'s slots per scene (done: `ready/`).
2. Save each reply as `../held_out_parts/<scene>.json`.
3. Merge them into one `conversations` list, `../independent_test.json`.
4. Run `python benchmarks/held_out_kit/check.py benchmarks/independent_test.json` and fix the
   labels by eye.
5. Run `xtalk run --name independent --conversations benchmarks/independent_test.json`.
