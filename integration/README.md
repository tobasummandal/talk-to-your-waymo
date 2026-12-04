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
| `answer.py`, `prompts/` | our last stage: X-CPS's evidence, our prompt, road users placed in the car's own frame |
| `styled_llm.py` | `StyledClient`: holds back X-CPS's explanation call for `answer.py` (default), or adds one system message to it (`own_prompt=False`) |
| `evaluate.py` | the `memory+prompt` variant on the benchmark, next to `xtalk run`'s three |
| `precompute.py` | scores every moment of a scene before a demo, so answers skip attribution |
| `demo.py` | terminal demo: `python -m integration.demo --scene red_light --model sol` |
| `test_integration.py` | offline tests of the whole chain (`python -m pytest integration`) |
| `emotion_server.py` | serves UI D (`mocks/mock-d-dashboard.html`) with the real emotion estimate: classifier, HMM, voice tension, style (below) |
| `test_emotion_server.py` | its tests, with fake models (`python -m pytest integration/test_emotion_server.py`) |

Run from the repository root with the environment that has X-CPS (`../xcps-shared/.venv/bin/python`).
`--model offline` needs no API key.

## The emotion server: UI D with the real emotion estimate

`emotion_server.py` serves mock D and computes every emotion it shows with the team's components,
run unchanged: Kate's GPT-2 classifier and HMM, Justin's voice tension (audeering arousal, rider-
baseline mode) and cost-based style, all through `speech/estimator.py`'s `EmotionEstimator`. X-CPS's
answers stay scripted in the mock. It needs `emotion_classifier/requirements-speech.txt`, not X-CPS's
environment, and Kate's GPT-2 weights (`emotion_classifier/README.md`, "GPT-2 weights are not in git,
and they are pinned").

```
python -m integration.emotion_server               # then open http://127.0.0.1:8765/
python -m integration.emotion_server --asr-device cpu --no-speech --text-model transformer_encoder_asr
```

- **Typed questions** go to `POST /api/emotion/text` before their turn starts; the reply is the belief,
  state, style, directive and reason. The page keeps the ride's observations and sends them back each
  time, so the server keeps no state and Reset is the page's alone.
- **Spoken questions.** Settings > "Microphone, local recogniser + voice tension" records in the
  browser and sends 16 kHz audio to `POST /api/emotion/speech`: faster-whisper `small.en` on the Apple
  GPU (`--asr-device mps`, the default; it falls back to the CPU on its own and says so) and the
  arousal model side by side. Both channels update the HMM once (words with the transcript's own
  sensor model, `confusion_matrix_asr.json`; the voice at half weight until the rider has a baseline).
  Audio stays on this computer. When the recogniser heard nothing or is unsure, the page asks
  "I heard: ... is that right?" and nothing is counted until the passenger confirms, edits or types
  it (`POST /api/emotion/confirm`). The browser's own recogniser still works as before (words only).
- **Models.** GPT-2 by default; if it cannot load (weights missing or not the pinned file), the server
  falls back to `transformer_encoder_asr` and the page's header says which model is reading. The
  models load and are warmed up at start-up (speech in the background, about 10 s).
- **Overrides** stay in the page. With `--override-log labels.jsonl` the server appends, as labels,
  each question counted while the passenger has pinned a state ("keep this for my next questions"); a
  spoken question that needs confirmation is logged once, when confirmed. One-off corrections ("Not
  right? Pick how you feel" without the pin) never reach the server and are not logged.
- **Offline.** Opened from `file://` or with the server down, mock D falls back to its old lexical
  stand-in, labelled "offline stand-in, not the model" in the header, the emotion pill and the
  Emotion tab.
- **Measured** (MacBook, Apple silicon, server warm, 3 Dec 2026; `small.en` on mps): typed question
  35 ms median / 37 ms p90 round trip (200 test questions; 24 / 36 ms from the page); spoken question
  540 ms median / 590-610 ms p90 (48 TTS questions, 6 voices; recogniser 500 ms, voice 190 ms in
  parallel, classifier + HMM 36 ms); server memory 2.1-2.4 GB at peak. The Pipeline tab shows each
  question's measured emotion timings.

## What a run shows (red_light, GPT-6.1 Sol, 2 Dec 2026)

| Asked | Question | Emotion -> style | Answer |
|---|---|---|---|
| 7.2 s | Why did the car keep its speed at 7 seconds? | confused -> confused | plain words, one analogy ("like a small steering correction"), but still X-CPS's 3-paragraph layout |
| 8.5 s | Is the car behind us going to hit us?? | anxious -> anxious | "At 8.5 seconds, the car behind-left is 25 m away; we're traveling at 10.0 m/s and planning to brake. [...] its prediction does not establish whether that car will hit us." |
| 9.5 s | What is its predicted position now? | calm -> anxious (cost rule keeps the careful style) | about agent 2 at 9.5 s (memory resolved "its"), two sentences |

About 12 s and $0.005-0.02 per turn.

## Our own last stage (changes to X-CPS's behaviour, made on our side)

X-CPS is still never edited. `StyledClient(defer=True)` lets X-CPS read the question, ground it, run
attribution and the rule checks, and holds back only its final explanation call; `answer.py` then
sends our prompt (`prompts/answer_system.md`, `prompts/answer_user.md`) built from the same evidence.
Still one explanation call per question. What it fixes:

| Problem in X-CPS's answer | On our side |
|---|---|
| 3-paragraph template fights the passenger's style | our prompt; the style sets the length |
| Positions given as map offsets (`relative_position: [28.8, -8.9]` for a car 29 m *behind-left* while the car faces -x), read by models as "ahead and to the right" | coordinates removed; every road user described in the car's frame, now and predicted in 0.5 s |
| Frame numbers as times ("timestamp": 70 for 7.0 s) | removed; the prompt states the moment in seconds |
| Feature names, SHAP values and compass headings quoted to passengers | the prompt asks for their meaning in words |

Same three questions as above with Sol: "The car is 24 metres behind and 8 metres to our left,
moving at 12 metres per second while we're at 10. The available prediction doesn't tell me whether it
will hit us." / "It's currently 20 metres behind us and 9 metres to the left. At 10 seconds, it's
predicted to be 15 metres behind and 9 metres left of where we are now." About $0.003 per answer.

**Where the time goes** (a question about a moment not seen before): reading the question 5.6 s (two
calls, now sent together), X-CPS's evidence 23.8 s (almost all attribution), our answer 3.2 s.
`precompute.py` moves the attribution before the demo.

**Seconds per follow-up question** (median, attribution precomputed, empty response cache per
variant, 3 Dec 2026; 9 study-scene and 10 long-drive turns per cell, so rough):

| Variant | gpt-4o, study | gpt-4o, long | Sol, study | Sol, long |
|---|---|---|---|---|
| X-CPS alone | 3.0 | 4.2 | 6.4 | 11.6 |
| transcript | 3.2 | 4.7 | 11.6 | 13.5 |
| memory | 2.6 | 3.9 | 11.3 | 13.0 |
| memory+prompt | 2.4 | 2.4 | 5.7 | 5.8 |

Our prompt asks for short answers, so Sol writes much less than with X-CPS's 3-paragraph template;
that output length, not the memory, is most of Sol's time. A moment that is not precomputed adds
about 24 s of attribution.

## What still has to change

Found by running the parts together. Owners are suggestions.

**Emotion (Kate)**
1. **The classifier is certain and often wrong on real questions.** Probabilities come out at exactly
   1.0, and "Why did the car keep its speed at 7 seconds?" is labelled *confused*. "Oh no, is the car
   behind us going to hit us?? How did it influence that?" is labelled *curious* (the second sentence
   wins), while the first sentence alone is *anxious*. With certain labels the HMM follows each one
   almost completely (confused 0.79 -> curious 0.88 in one turn), so it smooths little. Options:
   calibrate (temperature scaling on held-out data), classify the passenger's words per sentence and
   keep the most anxious, or try the GPT-2 model. GPT-2 is now the emotion server's model, with Kate's
   weights pinned by hash; it is just as certain (mock D's "Wait, is that car going to hit us?!" reads
   *confused* at 98%), so calibration is still open. `Session` still uses `transformer_encoder_asr`.
2. Most X-CPS questions start with "why"; check how often plain "why" questions read as *confused*
   (with GPT-2, all three of mock D's "why" questions do).

**Speech (Justin)**
3. **One environment.** The speech path's packages (`faster-whisper`, `librosa`, `soundfile`,
   `transformers`, `nltk`) are not in X-CPS's environment, so 5 of the 107 emotion tests fail there,
   and spoken input has not been run end to end through `Session`. Either install
   `requirements-speech.txt` into the X-CPS environment or run speech as a separate process that sends
   `SpeechTurn`s. Done for UI D's emotion: `emotion_server.py` is that separate process.
4. **Wire the button.** Done in UI D for the emotion estimate (the emotion server above). Answers are
   still scripted there: `Session.ask_spoken(turn)` is ready and uses `turn.t_onset` as the question's
   time, but nothing calls it yet; the emotion server's speech reply carries the `SpeechTurn` fields
   (`turn`) for when answers come from `Session`.
5. Optional: the referring word's time (`SpeechTurn.words`) instead of the onset, as INTEGRATION 2a
   suggests. The memory takes one time per question today.

**Prompt (Tobasum)**
6. **`styled_llm.system_message` is a first version** of the prompt: directive, recorded scene at the
   moment asked (distances, speeds), scene update, last 3 turns. Adding the scene facts is what let the
   anxious answer lead with the gap (without them: "the gap and closing speed aren't provided").
7. ~~X-CPS's templates force a 3-paragraph answer~~: done, our own last stage (above). The prompt
   text in `prompts/` is a first version to refine.
8. ~~The benchmark does not measure the prompt~~: `evaluate.py` adds `memory+prompt` (and
   `memory+prompt-neutral` without the emotion style) to a run; `xtalk judge` then grades it.

**X-CPS (ask Guocheng; we cannot change it)**
9. **Position words.** X-CPS's evidence gives positions as map offsets labelled "relative", which
   models read in the car's frame; it called the car behind-left "ahead and to our right". Worked
   around in our last stage; still worth telling Guocheng (it may also explain conversation_memory's
   README caveat 2). The scene's "left camera" for a car behind-left is the scene's own label.
10. **Frame numbers printed as seconds** in the information-retrieval prompts ("Timestamp: 70" for
    7.0 s). Worked around in `xtalk.llm.fix_frame_timestamps` for every variant.
11. Planner accuracy on long nuPlan drives (conversation_memory README, "Long drives from nuPlan").

**Everyone**
12. **One package or three folders.** INTEGRATION.md planned one `xcps_conversation/` package; the code
    now lives in three folders joined by `sys.path` (see `session.py`). Fine for the demo; decide before
    the final hand-in.
13. **Latency.** Precompute the demo scenes (`precompute.py`); the reading calls are sent together.
    INTEGRATION 6's instant acknowledgement and provisional answer are still not built (UI).
