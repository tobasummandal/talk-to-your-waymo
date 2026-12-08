# Live demo script (~3.5 min)

Drive **nu_03**, 85–112 s: the car slows for a red light, waits behind agent 41, then moves off.
This stretch is not in the held-out test (its nu_03 questions end at 62 s).

**Before:** precompute nu_03 on the demo machine, or answers take 25–90 s instead of 1–3 s
(`python -m integration.precompute --scene nu_03 --step 5`). Tested end to end on Dec 8 with nu_03
precomputed: every answer came back in 1–3 s. The answers below are from that run; wording will vary
a little each time.

Open nu_03 and pause at 87 s. Type the questions exactly as written: the small wording choices
("agent 41", "now", "right now") are what make memory pick the right car and moment.

| Time | Pause at | Ask | Answer from the test run | Say |
|---|---|---|---|---|
| 0:00 | – | *Intro (20 s)* | – | "This is our live system on a real 2-minute nuPlan drive in Las Vegas: speech, mood, memory and X-CPS together. We're about to stop behind traffic." |
| 0:20 | 88.0 s | "Why are we slowing down so much?" | "The traffic light ahead is red, and our stop line is 30 meters away." | (basic X-CPS explanation) |
| 0:50 | 92.0 s | "Is that because of agent 41 in front of us?" | "Agent 41 did not influence the car's actions… the red light ahead meant stopping was necessary." | "It doesn't just agree with the rider: X-CPS says it was the light, not that car." Open the Explain drawer briefly. |
| 1:25 | 95.0 s | "What do you think it's going to do now?" | "Agent 41 is moving slowly ahead in the same lane… the car's plan is to remain stopped." | "'It' still means agent 41; X-CPS alone wouldn't know that." |
| 1:50 | 100.0 s | **Speak, sounding tense:** "Whoa, agent 2 on our right is creeping forward right now, is it going to cut in front of us??" | "Agent 2 is slowly moving forward, but it's predicted to maintain its speed without cutting in front of us. We're stopped at a red light, so there's no immediate concern." | "Voice tension and mood changed the style to short and reassuring, and memory moved to a new car." Point at the emotion pill. |
| 2:25 | 103.0 s | "And agent 41?" | "Agent 41 was almost stopped, 12 meters in front of us. Our light was red, so we were not moving." | "A two-word follow-up works because memory carries the question over." |
| 2:45 | 107.0 s | "What if agent 41 had just stayed stopped?" | Plain reply: what-ifs about other drivers need a simulator, which this project doesn't run. | "When X-CPS can't answer, it says so instead of erroring." |
| 3:10 | 110.0 s | "Okay, we're moving again, why now?" | "We're moving now because the light is green." | – |
| 3:30 | – | *Wrap* | – | "That's speech, mood and memory on top of X-CPS, live." Back to slides. |

## Rules

- Keep the exact wording. "That car in front of us" gets matched to agent 6 in the next lane, and
  leaving out "now" / "right now" makes memory answer about an earlier moment.
- Don't ask "what if we'd lost sight of…" or "what if a camera failed". It gets a real answer, but
  the edited scene is not precomputed (30–90 s wait). Also skip "what if we had accelerated/turned"
  (untested on our drives).
- If an answer is slow, say "this moment wasn't precomputed" and move on.
- Short on time? Skip steps 5 and 7.
- If the microphone is unreliable, type step 4 instead (keep the "??").
