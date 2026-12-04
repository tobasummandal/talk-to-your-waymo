# The mocks

Four HTML mock UIs for the conversation layer, each showing the same drive and the same scripted
conversation from a different seat:

| Mock | File | For |
|---|---|---|
| A | `mock-a-passenger.html` | the passenger: an in-car display |
| B | `mock-b-console.html` | the researcher: the user-study and class-demo console |
| C | `mock-c-voice.html` | the passenger, voice first |
| D | `mock-d-dashboard.html` | the ride dashboard; the one the live system runs behind |

## Mock D

Mock D (`mock-d-dashboard.html`, the ride dashboard) is the one the system runs behind
(`python start.py` in the repository root; see the top-level README). Opened from `file://`, it
plays the scripted drive described below from `mock-d-data/`, with an offline stand-in for the
emotion estimate. Its data, maps and live mode are described in
[`mock-d-data/README.md`](mock-d-data/README.md).

## Mocks A-C

Mocks A-C are three single-file HTML pages. Each works offline from `file://` (open it in any
current browser by double-clicking): all CSS, JavaScript and scene data are inline, nothing is
fetched, and no LLM is called. All answers are scripted; the numbers inside them are computed in
the page from the embedded X-CPS tracks at the moment each question is asked.

## The scripted drive

**Data.** The drive plays six 12.4 s scenes back to back, labelled in every mock as a simulated
long drive: `multi_vehicle` → `crossing_vehicle` → `red_light` → `synthetic_cut_in` →
`multi_vehicle` → `crossing_vehicle` (74.4 s). Five segments are the real X-CPS study scenes
(tracks, recorded detector scores, recorded 0.5 s planner output; the console also shows every
10th front-camera frame). The fourth is **synthetic**, generated in the X-CPS scene format,
because the shipped scenes contain no cut-in or braking (the ego holds ~10 m/s throughout every
study scene). X-CPS scenes have no map, so the lanes in mocks A-C are illustrative; mock D draws
its own road (`mock-d-data/README.md`, "Maps").

**Scripted conversation** (identical in mocks A-C, for comparison):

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

## A. `mock-a-passenger.html`: passenger display

An in-car tablet or centre screen. Large speed and context line, a calm top-down view, short
answers, and proactive alerts as a toast. Every answer goes through ack ("Got it, looking at
0:12.9…") → italic quick answer → full answer, with a countdown. During events only the first
sentence shows; "More" reveals the rest. A "Remembering" strip lists the cars and actions in
memory. Tapping the emotion pill shows the estimate, its confidence and reason, and lets the
passenger choose a different state (optionally for later questions). "Based on" chips and timeline
markers open a snapshot of the exact moment.

## B. `mock-b-console.html`: researcher / study console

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

## C. `mock-c-voice.html`: voice-first, ambient

A status orb (listening, thinking with countdown, speaking, idle), large captions revealed word by
word as if streamed, a "what I heard" line with the emotion estimate and override chips, and event
cards with mini top-down snapshots for events, questions, grounding links and "things changed"
notices. "Hold to talk" simulates speech by transcribing the next scripted question. A toggle
switches between **pause the car while answering** and **keep driving**; each completed drive adds a
row to a comparison table (answers, stale answers, total time the car was held, average drive time
elapsed while waiting). Optional speech output uses the browser's built-in voice and is off by
default.

## How the mocks answer the advisor's questions

| Question | Where to look | Answer the mocks propose |
|---|---|---|
| How does continuous Q&A actually work? | B → Memory tab; A → Remembering strip; t3, t6 | Each turn stores the moment asked, the resolved cars (keyed by scene and id) and the ego action explained. Follow-ups are resolved against that memory before calling X-CPS, which receives a self-contained question with `Question.agent_id` and `time_s` set (`../docs/INTEGRATION.md` §1). |
| Does the AV keep moving or pause? | C → mode toggle and comparison table; B → condition switch | Both are implemented. At X-CPS's ~20 s latency, keep-driving made 4 of 6 full answers stale in the scripted drive (an average of 14.5 s of driving during each wait); pause made none stale but held the car 87 s in total. The proposed design keeps driving, answers instantly with a provisional answer from scene data, ties the full answer to the moment asked, and flags what changed. Pause remains a study condition, since a real car cannot stop to talk. |
| How is emotional state defined and detected? | B → Emotion tab; the emotion pill in A, the "I hear" line in C | Four states (calm, curious, anxious, confused) estimated from the wording with a transparent cue lexicon, shown with confidence and reason, always overridable by the passenger; overrides double as labels for evaluating the estimator (`../docs/INTEGRATION.md` §2). |
| What changes per state, and why adapt? | B → Variants tab; override any turn in A or C | Anxious: short, the current safety fact first. Curious: planner, predictor and attribution detail with numbers. Confused: plain words and an analogy. Calm: about three sentences. The facts are identical across states; only length, vocabulary and ordering change. One answer cannot serve all four: the curious t6 answer is ~120 words of planner detail that an anxious passenger at 0:42 cannot absorb. |
| How does driving context factor in? | B → Context tab; "withheld by context rule" lines; A's context pill | Events detected from the tracks set a level: active (crossing, cut-in, hard braking) → one sentence, the rest deferred; notable (red light, a car passing) → at most three sentences; cruising → full detail. Context also drives proactive explanations, with a cooldown and suppression while the passenger is mid-question. |
| How does this extend the real-time explanation paper? | B as the study instrument | That paper evaluated real-time explanations; it did not generate them. Here X-CPS generates them from the driving stack's own evidence, and this layer makes them real-time and conversational: instant provisional answers, staleness handling, proactive offers, memory and adaptation. The console logs every turn (state, context, latency, staleness, the exact data used), so the paper's evaluation can be rerun on generated explanations and on the pause versus keep-driving conditions. **TODO:** add the paper's citation. |

The mocks use a cue lexicon for emotion; the live system behind mock D uses the team's classifier
instead (`../emotion_classifier/README.md`).
