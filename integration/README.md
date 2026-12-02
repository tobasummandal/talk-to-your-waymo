# Integration: speech, emotion, memory and X-CPS in one conversation

This folder ties the parts together without changing them. Everything here is glue: Kate's
classifier and HMM (`emotion_classifier/`), Justin's speech input and style policy
(`emotion_classifier/speech/`), Tobasum's conversation memory (`conversation_memory/`, package
`xtalk`), and X-CPS (`external/xcps-shared`, unmodified).

```
question: typed text, or Justin's SpeechTurn (asked at t_onset, when the passenger started talking)
   |
   +--> EmotionEstimator (Kate's classifier + HMM, Justin's voice channel and cost-based style)
   |       -> state, style, directive ("At most 2 short sentences. Lead with the current safety fact...")
   |
   +--> conversation memory: which road user and which moment, what changed, earlier turns
   |       -> resolved question for X-CPS + prompt context
   |
   +--> X-CPS (reading calls, evidence, attribution) through StyledClient
           -> the explanation call gets one extra system message: directive + scene facts + earlier turns
```

| File | What it does |
|---|---|
| `session.py` | `Session(scene, model)`: `ask(text, at_s)` and `ask_spoken(speech_turn)`, one turn at a time |
| `styled_llm.py` | `StyledClient`: adds the system message to X-CPS's explanation call only; `system_message()` is the prompt |
| `demo.py` | terminal demo: `python -m integration.demo --scene red_light --model sol` |
| `test_integration.py` | offline tests of the whole chain (`python -m pytest integration`) |

Run from the repository root with the environment that has X-CPS (`../xcps-shared/.venv/bin/python`).
`--model offline` needs no API key.

## What a run shows (red_light, GPT-6.1 Sol, 2 Dec 2026)

| Asked | Question | Emotion -> style | Answer |
|---|---|---|---|
| 7.2 s | Why did the car keep its speed at 7 seconds? | confused -> confused | plain words, one analogy ("like a small steering correction"), but still X-CPS's 3-paragraph layout |
| 8.5 s | Is the car behind us going to hit us?? | anxious -> anxious | "At 8.5 seconds, the car behind-left is 25 m away; we're traveling at 10.0 m/s and planning to brake. [...] its prediction does not establish whether that car will hit us." |
| 9.5 s | What is its predicted position now? | calm -> anxious (cost rule keeps the careful style) | about agent 2 at 9.5 s (memory resolved "its"), two sentences |

About 12 s and $0.005-0.02 per turn.

## What still has to change

Found by running the parts together. Owners are suggestions.

**Emotion (Kate)**
1. **The classifier is certain and often wrong on real questions.** Probabilities come out at exactly
   1.0, and "Why did the car keep its speed at 7 seconds?" is labelled *confused*. "Oh no, is the car
   behind us going to hit us?? How did it influence that?" is labelled *curious* (the second sentence
   wins), while the first sentence alone is *anxious*. With certain labels the HMM follows each one
   almost completely (confused 0.79 -> curious 0.88 in one turn), so it smooths little. Options:
   calibrate (temperature scaling on held-out data), classify the passenger's words per sentence and
   keep the most anxious, or try the GPT-2 model (its weights are not in the repo).
2. Most X-CPS questions start with "why"; check how often plain "why" questions read as *confused*.

**Speech (Justin)**
3. **One environment.** The speech path's packages (`faster-whisper`, `librosa`, `soundfile`,
   `transformers`, `nltk`) are not in X-CPS's environment, so 5 of the 107 emotion tests fail there,
   and spoken input has not been run end to end. Either install `requirements-speech.txt` into the
   X-CPS environment or run speech as a separate process that sends `SpeechTurn`s.
4. **Wire the button.** `Session.ask_spoken(turn)` is ready and uses `turn.t_onset` as the question's
   time; nothing calls it yet (mock C's live mode, or the dashboard's `/api/speech/step`).
5. Optional: the referring word's time (`SpeechTurn.words`) instead of the onset, as INTEGRATION 2a
   suggests. The memory takes one time per question today.

**Prompt (Tobasum)**
6. **`styled_llm.system_message` is a first version** of the prompt: directive, recorded scene at the
   moment asked (distances, speeds), scene update, last 3 turns. Adding the scene facts is what let the
   anxious answer lead with the gap (without them: "the gap and closing speed aren't provided").
7. **X-CPS's C/D/E templates force a 3-paragraph answer**, which the confused and calm styles fight
   (INTEGRATION 2, option 1: build our own last-stage prompt from X-CPS's evidence). Decide whether the
   system message is enough or the last stage is rewritten.
8. **The benchmark does not use any of this yet.** `xtalk run`'s memory variant resolves the question
   but sends X-CPS's own prompt; add a `memory+prompt` variant that goes through `StyledClient` so the
   prompt's effect is measured.

**X-CPS (ask Guocheng; we cannot change it)**
9. **Position words.** X-CPS called the car behind-left "ahead and to our right" and said it was seen by
   the "left camera"; the same left/right disagreement as conversation_memory's README caveat 2.
10. **Frame numbers printed as seconds** in the information-retrieval prompts ("Timestamp: 70" for
    7.0 s). Worked around in `xtalk.llm.fix_frame_timestamps` for every variant.
11. Planner accuracy on long nuPlan drives (conversation_memory README, "Long drives from nuPlan").

**Everyone**
12. **One package or three folders.** INTEGRATION.md planned one `xcps_conversation/` package; the code
    now lives in three folders joined by `sys.path` (see `session.py`). Fine for the demo; decide before
    the final hand-in.
13. **Latency.** About 12 s per answer (X-CPS's three model calls plus attribution); INTEGRATION 6's
    acknowledgement and provisional answer are not built.
