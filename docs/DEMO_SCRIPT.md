# Live demo script (~3.5 min)

Drive **nu_03**, 85–112 s: the car slows, waits behind a stopped car (agent 41), then moves off.
This stretch is not in the held-out test (its nu_03 questions end at 62 s).

**Before:** precompute nu_03 around 85–112 s on the demo machine, or answers take 25–90 s instead
of 3–6 s (`python -m integration.precompute --scene nu_03 --step 5`). Run the script once before
presenting: the expected answers below come from the recorded scene, not from a test run.

Open nu_03 and pause at 87 s. Use the agent ids shown on screen.

| Time | Pause at | Ask | Expected answer | Say |
|---|---|---|---|---|
| 0:00 | – | *Intro (20 s)* | – | "This is our live system on a real 2-minute nuPlan drive in Las Vegas: speech, mood, memory and X-CPS together. We're about to stop behind traffic." |
| 0:20 | 88.0 s | Type: "Why are we slowing down so much?" | Slowing for stopped traffic ahead | (basic X-CPS explanation) |
| 0:50 | 92.0 s | Type: "Is it because of that car in front of us?" | Agent 41, stopped ~12 m ahead | "Memory worked out which car 'that car' is." Open the Explain drawer briefly. |
| 1:25 | 95.0 s | Type: "What do you think it's going to do next?" | Prediction for agent 41 | "'It' still means agent 41; X-CPS alone wouldn't know that." |
| 1:50 | 100.0 s | **Speak, sounding tense:** "Whoa, agent 2 on our right is creeping forward, is it going to cut in front of us??" | Agent 2 is creeping in its own lane; calmer, reassuring answer | "Voice tension and mood changed the style, and memory moved to a new car." Point at the emotion pill. |
| 2:25 | 103.0 s | Type: "And agent 41?" | Still stopped | "A two-word follow-up works because memory carries the question over." |
| 2:45 | 107.0 s | Type: "What if agent 41 had just stayed stopped?" | Plain reply: what-ifs about other drivers need a simulator (CARLA) | "When X-CPS can't answer, it says so instead of erroring." |
| 3:10 | 110.0 s | Type: "Okay, we're moving again, why now?" | Traffic ahead pulled away | – |
| 3:30 | – | *Wrap* | – | "That's speech, mood and memory on top of X-CPS, live." Back to slides. |

## Rules

- Don't ask "what if we'd lost sight of…" or "what if a camera failed". It gets a real answer, but
  the edited scene is not precomputed (30–90 s wait). Also skip "what if we had accelerated/turned"
  (untested on our drives).
- Avoid traffic-light questions (nuPlan has no camera images).
- If an answer is slow, say "this moment wasn't precomputed" and move on.
- Short on time? Skip steps 5 and 7.
- If the microphone is unreliable, type step 4 instead (keep the "??").
