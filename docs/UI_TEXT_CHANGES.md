# Dashboard text pass (railway branch, 10 Dec 2026)

What was removed or reworded in the live dashboard (`mocks/mock-d-dashboard.html`), so it can be
put back if something turns out to be needed. Rules followed: say each thing once, in one place;
no middle dots as separators (commas, semicolons, "at", or plain spacing instead); details that
are for us rather than the passenger stay in the Explain panel and hover titles.

Before this pass, the page is at commit 462cb0f.

## Text, line by line

| Where | What changed |
|---|---|
| Header badge (mock drive) | dots replaced |
| Header badge (live drive) | removed "Real drive" (the drive id already says nuPlan); dots replaced |
| Header emotion source | dot replaced |
| Settings: shortcuts | dots replaced |
| Map: proactive toast | removed "Offered without being asked" (the toast is itself the offer; the event name stays) |
| Map: map tag (static) | dot removed |
| Map: map tag (per scene) | dots removed before the about link |
| Map: speed box | dot replaced |
| Map: scene tag | removed the time into the scene (the header clock shows the time) |
| Map: traffic light | dot replaced |
| Map: traffic light detail | removed "commanded"; probability as a percentage |
| Map: driving context chip | removed "short answers" / "brief answers" (answer length is shown in the Explain panel) |
| Timeline caption | removed "click to seek" (the timeline is a slider with a pointer cursor) and the scene name on the right (it repeats the scene tag above and the timeline labels); dot separators removed |
| Timeline caption (script) | the scene caption it filled is gone |
| Chat: empty state | removed the mute note (the Voice button in the header says it) |
| Chat: empty state (after Reset) | same as above |
| Chat: no suggestions | removed the filler shown when no suggestion fits |
| Chat: your question meta | removed the scene number |
| Chat: emotion pill | the stand-in warning shortened to "(stand-in)" (the header badge carries the full warning); dots replaced |
| Chat: answer header while waiting | dots replaced |
| Chat: answer header | removed the answer length ("full detail", "brief"; in the Explain panel's Pipeline tab); dots replaced; added the answer time and what precomputing saved |
| Chat: offered card | removed "not asked" ("Offered" says it) |
| Chat: memory strip | removed the question count; dots replaced |
| Voice: what it heard | stand-in warning shortened; dots removed |
| Voice: question line | removed "answer about … style" (shown with the answer in Chat and in Explain) |
| Voice: recent (you) | dot replaced |
| Voice: recent (answer) | dot replaced |
| Voice: recent (offered) | dot replaced |
| Voice: status | removed "(still driving)" (the moving map shows it); dot replaced |
| Voice: status | removed "Idle" |
| Snapshot title | dot replaced |
| Snapshot facts | dots replaced |
| Explain: question picker | dots replaced |
| Explain: belief tooltip | dot replaced |
| Explain: belief tooltip | dots replaced; stand-in shortened |
| Explain: classifier probabilities | dots replaced |
| Explain: channels | dot removed |
| Explain: voice channel | dot replaced |
| Explain: voice channel | dot replaced |
| Explain: voice channel | dot replaced |
| Explain: memory names | dots replaced |
| Explain: evidence category | dot replaced |
| Explain: driving context | dot replaced |
| Explain: memory trace | dot replaced |
| Explain: last action | dot replaced |
| Transcript download (file text) | dots replaced |
| Transcript download (file text) | dot removed |
| Explain: emotion table | dot replaced |
| Explain: style costs | dot replaced |
| Explain: memory focus | dot replaced |
| Explain: memory trace (mock) | middle-dot bullet replaced with a dash |
| Explain: Pipeline tab (live) | added: this answer's time, X-CPS scoring time for the moment, and the time without precomputing |
| Chat and voice: "Things changed since you asked" | "Now:" is no longer doubled ("Now: Now: …", "Now: Update since …") and no longer shown alone when there is no update |

## Other changes in the same pass

- **Voice captions**: the spoken answer no longer scrolls. Three lines are visible; words appear as
  they are spoken and the lines move up as the answer goes on (`captionFollow`). Respects reduced motion.
- **Answer timing**: each live answer says how long it took and, when X-CPS's scores for that moment
  were precomputed, about how long it would have taken without precomputing. The backend measures
  scoring time when it scores a moment (`xtalk.evidence_cache.CachedModels`, a `.seconds` file next
  to each cached entry) and reports it as `scoring` in the reply (`integration/session.py`). Moments
  cached before this change have no time recorded, so their answers show only the answer time.
- **Answers no longer talk over each other**: a new question stops what the car is still saying; an
  older question's answer that arrives after a newer question goes into the chat silently (not
  spoken, not captioned); an unprompted heads-up waits instead of cutting into an answer.
- **One-line answers** (second pass, replaces the "Conversational, about 3 sentences" style below):
  calm "One short sentence, the way a person would say it ("Because the car in front stopped."). No
  numbers."; anxious "One short, steady sentence on what the car is doing to keep us clear. No
  numbers, and never promise safety the facts do not show."; confused "One plain sentence, like
  explaining to a friend. No numbers and no technical words."; curious "Two or three plain sentences:
  what happened, why, and what the car was watching. One number at most." The prompt now asks for no
  measurements unless the passenger asks for a number, and never mentions the planner, model,
  attribution, features, scores or agent numbers.
- **Spoken heads-ups** (`integration/drives.py`): one plain sentence, no numbers. Removed: speeds
  ("from 9.8 to 4.1 m/s"), deceleration ("3.2 m/s² at the peak"), distances ("60 m ahead", "stop line
  12 m ahead", "2 m right of our path"), sideways speed, time gap ("1.4 s at our speed"), how long we
  were stopped or on red.
- **Quick answer while waiting** (live): "One moment, let me check." instead of our speed and the gap
  to the car ahead; "Checking what happened." instead of "Waiting for the full answer (X-CPS + model)".
- **Fallbacks** (`integration/session.py`): shorter "can't answer" lines (no simulator or camera
  explanation); slow notice "This one takes a bit longer, about 20 seconds."
- **Conversational answers** (first pass): the calm style was "X-CPS default, trimmed to about 3 sentences", so
  most answers read like planner output. It is now "Conversational, about 3 sentences: what happened
  around us and why, in everyday words, with one number at most", and the answer prompt
  (`integration/prompts/answer_system.md`) has a "How to say it" section: answer first, explain with
  the road and other road users rather than the system's insides, describe attribution as what the
  car was watching (not as a cause). Our speed now comes with mph in the prompt, so the model does
  not convert units itself. The curious style still gets the full X-CPS structure.
