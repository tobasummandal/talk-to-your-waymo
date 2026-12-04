# Prompt for writing held-out conversations with an LLM

Use **Claude or Gemini** (not GPT-6.1 Sol or gpt-4o: those are the models being tested). One chat
per scene. Paste everything between the lines, then fill the three `<<...>>` slots:

1. `<<SCENE FACTS>>`: the whole of `scene_facts/<scene>.md`.
2. `<<STUDY QUESTIONS>>`: the entries for that scene from `study_questions.json` (none for nuPlan
   drives; write "none").
3. `<<REAL PHRASING>>`: 15-30 lines written by real people about driving, to copy the *voice*,
   not the content. Good sources: rider posts and comments on r/waymo ("why did it just stop
   there??"), Talk2Car's human-written commands ("park behind the white van on the right"), or
   questions your friends ask out loud after watching the scene video. DriveLM and nuScenes-QA
   questions are mostly templated, so they add little voice.

Then save the reply as `benchmarks/held_out_parts/<scene>.json`, merge the scenes into one
`conversations` list in `benchmarks/independent_test.json`, and run
`python benchmarks/held_out_kit/check.py benchmarks/independent_test.json`.

---

You are helping build a test set for a system that answers a passenger's questions about what a
self-driving car is doing, during the ride. Write realistic conversations: what a real passenger
would say out loud, turn after turn, while the drive goes on.

## The drive

<<SCENE FACTS>>

## What the system can answer (stay strictly inside this)

- A, fact: the car's speed or heading; a road user's *predicted* position or direction; the
  traffic light's colour or how likely it is red. NOT a road user's current speed.
- B, behaviour: what a road user, or the car, was doing at some moment.
- C, why: why the car did something; how a road user influenced the car.
- D, why not: why the car did not slow down, stop or react.
- E, what if: the front camera failed; a road user stopped being seen from some moment on; the
  light turned red. NOT "what if that car sped up".

## Real questions from a user study on this drive (each one fully spelled out)

<<STUDY QUESTIONS>>

## How real people talk (copy the voice, not the content)

<<REAL PHRASING>>

## What to write

<<N, e.g. 4>> conversations of 3-6 turns. For each:

- Start some conversations from a study question above, reworded the way a passenger would say it
  out loud. Start the others fresh.
- Then follow up the way people do in conversation. They rarely repeat themselves: "it", "that
  one", "the other car", "the one behind", "then", "back then", "just now", "a few seconds ago",
  "why?", "and now?", "wait, what about...". Some turns move on to a new road user or a new
  moment. Some turns go back to something from two or three turns earlier.
- Mix moods across conversations: nervous ("is that car going to hit us??"), confused, curious,
  calm. Spoken, so short, sometimes run-on or a bit messy. No technical words like "agent",
  "ego", "SHAP" or "frame" unless the passenger would plausibly use them; "agent 11" is fine only
  when the passenger reads it off a screen, and only for the first mention.
- Only ask about road users and moments that appear in the facts above, at that moment.
  For `crossing_vehicle` and `multi_vehicle`, refer to a road user the first time by its number
  ("the car marked 11"), not by left or right.
- `asked_at` (seconds into the drive) must increase and stay inside the drive. Questions about the
  past refer to moments before `asked_at`; "now" means `asked_at`.

## Output: JSON only, this layout

```json
{"conversations": [
  {"id": "<scene>_h1", "scene": "<scene>", "mood": "nervous",
   "turns": [
     {"text": "what the passenger says", "asked_at": 7.5,
      "gold": {"agent": 2, "time_s": 6.0, "category": "B"},
      "why": "one line: which road user and which moment the passenger means, and why"}
   ]}
]}
```

- `gold.agent`: the road user the question is really about, as a number; `null` for the car
  itself or the traffic light.
- `gold.time_s`: the moment the question is really about (not when it is asked), to 0.5 s.
- `gold.category`: A, B, C, D or E as above.
- `why`: for the person checking your labels; be explicit ("'it' = agent 2 from turn 2; 'then' =
  7 s from turn 1").
