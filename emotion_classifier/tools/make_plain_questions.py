"""Make av_passenger_questions_plain.csv: passenger questions with no helper cues.

In av_passenger_questions_2000.csv most questions carry a stock cue that names the feeling ("That
really scared me.", "No rush.", "Wait, ..."), each cue always with one label, so a classifier can
learn the cue instead of the question. Passengers in the car rarely add one. Kate's GPT-2 reads 44%
of its own test questions correctly once the cues are removed, and most "Why ...?" questions as
confused.

This file is a second dataset, generated from question frames written for it, in which the emotion is
carried only by what is asked:

| emotion  | what the question is about                                                  |
|----------|------------------------------------------------------------------------------|
| anxious  | danger to us now: a collision, too close, too fast, braking hard, safety       |
| calm     | routine information: arrival, route, speed limit, a plain "why did we stop?"   |
| curious  | how the car works: sensors, predictions, how it decides, what it weighed       |
| confused | the car did something that does not fit: no reason visible, contradicts the light, the screen or the route |

Kept out on purpose:
- no feeling statements or stock tags ("I'm nervous", "Just wondering", "Huh?");
- no opener that marks a label: "Why ...", "What ...", "Is ...", "Can ..." frames exist for every
  emotion, and spoken fillers ("Wait,", "Hey,", "So,", "Okay,", "Um,") are added at the same rate
  (FILLER_RATE) to every emotion, so they carry no signal;
- road users, places, manoeuvres and times come from shared pools used by all four emotions (calm
  frames that name a manoeuvre use only the everyday ones, ROUTINE: no swerving or hard braking);
- "Why ...?" questions are WHY_SHARE of every emotion, since a "why" is what X-CPS answers;
- one punctuation mark: every question ends in a single "?".

Columns: question, emotion, frame (the frame's id, e.g. "anxious_03"), split ("train" or "test").
The split holds out whole frames (chosen with SEED until an emotion has TEST_PER_EMOTION test
questions, at least one "why" frame and one other among them), so test
questions use wordings never seen in training, not only new slot fillings. 500 questions per
emotion; the labels are the frame's, written for this file, not annotated by passengers.

Run from emotion_classifier/:

    python tools/make_plain_questions.py
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd

EC_DIR = Path(__file__).resolve().parents[1]
OUT = EC_DIR / "av_passenger_questions_plain.csv"
SEED = 42
PER_EMOTION = 500
TEST_PER_EMOTION = 100  # held-out frames are added until an emotion has at least this many test questions
FILLER_RATE = 0.25
MAX_PER_FRAME = 40  # so no one wording dominates an emotion
WHY_SHARE = 0.35  # share of each emotion's questions that start with "Why" (or "How come")
FILLERS = ["Wait, ", "Hey, ", "So, ", "Okay, ", "Um, "]

AGENT = ["the cyclist", "the pedestrian", "that truck", "the bus", "the car on our left", "the car on our right",
         "the car behind us", "the motorcycle", "the delivery van", "the kid on the scooter", "the jogger",
         "the car merging in", "the taxi pulling out", "the person with the stroller", "the SUV next to us",
         "the dog on the sidewalk", "the car backing out", "the school bus"]
LEAD = ["the car ahead", "the truck in front of us", "the bus ahead", "the SUV in front of us", "the van ahead",
        "the car we're following"]
PLACE = ["the intersection", "the crosswalk", "the on-ramp", "the roundabout", "the stop sign", "the school zone",
         "the parking lot exit", "the bridge", "the tunnel exit", "the light", "the construction zone",
         "the four-way stop", "the merge", "the next corner"]
# (base, past, -ing)
MOVE = [("brake", "braked", "braking"), ("change lanes", "changed lanes", "changing lanes"),
        ("slow down", "slowed down", "slowing down"), ("speed up", "sped up", "speeding up"),
        ("swerve", "swerved", "swerving"), ("stop", "stopped", "stopping"), ("turn left", "turned left", "turning left"),
        ("turn right", "turned right", "turning right"), ("pull over", "pulled over", "pulling over"),
        ("nudge to the right", "nudged to the right", "nudging to the right"), ("wait", "waited", "waiting"),
        ("merge", "merged", "merging"), ("go around", "went around", "going around")]
ROUTINE = [m for m in MOVE if m[0] in ("turn left", "turn right", "change lanes", "merge", "slow down", "stop", "wait")]
WHEN = ["just now", "back there", "a second ago", "at the last light", "on that curve", "near the bridge", ""]

FRAMES = {
    "anxious": [
        "Is {agent} going to hit us?",
        "Are we going to hit {agent}?",
        "Are we going to stop in time for {agent}?",
        "Why are we going so fast with {agent} right there?",
        "Why aren't we slowing down for {agent}?",
        "Did you see {agent} coming right at us?",
        "Why did we brake that hard {when}?",
        "Aren't we way too close to {lead}?",
        "What if {agent} pulls out right in front of us?",
        "Can you please slow down, {agent} is really close?",
        "Did we almost hit {agent} {when}?",
        "Is {agent} about to cut in front of us?",
        "Does the car know {agent} is right next to us?",
        "What happens if {lead} slams on its brakes?",
        "Why did {agent} get so close to us?",
        "Will we get through {place} before {agent} reaches us?",
        "Why are we still speeding up when {agent} is that close?",
        "Is it safe to {move} with {agent} so close?",
        "Why did we {moved} right in front of {agent}?",
        "Can we pull over right now?",
        "How close did we just come to {agent}?",
        "Is something wrong with the brakes?",
        "Why is {agent} heading straight for us?",
        "Should we really be going this fast through {place}?",
        "Are we going to crash into {lead}?",
        "Why didn't we stop for {agent}?",
        "Is {agent} going to run into us at {place}?",
        "Are we skidding?",
    ],
    "calm": [
        "How long until we get there?",
        "What's the speed limit on this road?",
        "Which way are we going at {place}?",
        "Why did we stop at {place}?",
        "Is the light at {place} red?",
        "Are we taking the highway or local roads?",
        "Can you tell me when we're five minutes away?",
        "Why are we going this speed?",
        "Is there much traffic ahead?",
        "Are we still on schedule?",
        "Did we just pass {place}?",
        "Why did we {move} {when}?",
        "What are we waiting for at {place}?",
        "Is {agent} waiting for us to go?",
        "Are we turning at {place}?",
        "Will we have to stop at {place}?",
        "How fast are we going right now?",
        "Did the car see {agent} back there?",
        "Is {lead} turning too?",
        "Why are we stopping here?",
        "Why are we in this lane?",
        "Is the road ahead under construction?",
        "How far is it to the next exit?",
        "Which lane will we be in after {place}?",
        "Will we go past the park on the way?",
        "Why did we start moving again?",
        "Is {agent} going to cross?",
        "What time will we arrive?",
        "Why did we let {agent} go first at {place}?",
        "Why did we {routine} for {agent}?",
        "Why are we {routineing} at {place}?",
        "Why are we following {lead}?",
        "Is {agent} going to wait at {place}?",
        "Will we {routine} at {place}?",
        "How long will we wait at {place}?",
        "Is {lead} going the same way as us after {place}?",
        "Did {agent} cross at {place}?",
        "Do we usually {routine} at {place}?",
    ],
    "curious": [
        "How do you decide when to {move}?",
        "What did your sensors pick up on {agent}?",
        "From how far away can you detect {agent}?",
        "Why did the planner decide to {move} {when}?",
        "What did you predict {agent} would do next?",
        "Which inputs made the car {move} {when}?",
        "How do you tell whether {agent} is about to move?",
        "What does the car pay the most attention to at {place}?",
        "How sure were you that {agent} would stay put?",
        "What would you have done if {agent} had moved into our path?",
        "Do you use the traffic lights or the other cars to decide when to go?",
        "How do you keep track of {agent} when it's hidden behind {lead}?",
        "What's the most important thing you check before you {move}?",
        "How many objects are you tracking right now?",
        "Does the car learn anything from drives like this one?",
        "How does the car know where the lanes are at {place}?",
        "How much did {agent} matter when the car decided to {move}?",
        "How quickly can you react if {agent} changes direction?",
        "Is your prediction for {agent} based on its speed or its heading?",
        "What would make you choose to {move} here?",
        "Why did you {move} instead of waiting?",
        "What does the car think {agent} is going to do?",
        "How does the car decide how much space to leave for {lead}?",
        "Which part of the system decided to {move} {when}?",
        "What made the car {move} {when}?",
        "How do you tell {agent} apart from a parked car?",
        "What is the car paying attention to right now?",
        "How would the car handle {place} at night?",
        "Why does the car leave more room for {agent} than for {lead}?",
        "Why did the car's prediction for {agent} change {when}?",
        "Why do you {move} earlier at {place} than a person would?",
        "Why does the car care where {agent} is looking?",
        "Why did the car pick this lane instead of the other one?",
    ],
    "confused": [
        "Why did we {move} when nothing was in the way?",
        "Why are we stopped if the light is green?",
        "Why did we {moved} and then go right back?",
        "Why is the screen showing {agent} when there isn't one?",
        "What does the yellow line on the display mean?",
        "Why did we go past {place} instead of turning?",
        "Is the car supposed to {move} here?",
        "Why did we {move} twice at {place}?",
        "Why are we still waiting when {agent} already went?",
        "Why didn't we {move} like the other cars did?",
        "Why does the map show a different route from the one we're on?",
        "Why did we slow down on an empty road?",
        "Do I need to do something, or is the car handling this?",
        "Why are we heading away from my destination?",
        "Why did we {move} {when} if {agent} wasn't even moving?",
        "What does it mean when {agent} turns red on the screen?",
        "Why did we stop so far back from {place}?",
        "Why did we take this exit when the route said the next one?",
        "Which of these cars are we supposed to be following?",
        "Why did the car say we're arriving when we're not there yet?",
        "Why are we in the turn lane if we're going straight?",
        "Why did we start moving and then stop again?",
        "How come we let {agent} go first when it was our turn?",
        "Why is the speed on the screen different from the sign?",
        "Why are we {moving} when the road is clear?",
        "Why did the car {move} when the light was green?",
        "Is that {agent} on the screen the same one I see outside?",
        "Why did we {move} if we weren't turning?",
        "Shouldn't we have turned at {place}?",
        "Wasn't the light at {place} green?",
        "Didn't the route say to {routine} at {place}?",
        "Are we supposed to be {moving} here?",
        "Is the car {moving} on purpose?",
        "Did the car mistake {agent} for something else?",
        "Was there something at {place} that I didn't see?",
        "What was the car reacting to {when} if nothing was there?",
        "Is the screen showing the right place for {agent}?",
        "Didn't we already pass {place}?",
        "Is {agent} on the screen supposed to be flashing?",
        "What does the car think is at {place}?",
    ],
}


def fill(frame: str, rng: random.Random) -> str:
    move, routine = rng.choice(MOVE), rng.choice(ROUTINE)
    s = frame.format(agent=rng.choice(AGENT), lead=rng.choice(LEAD), place=rng.choice(PLACE),
                     move=move[0], moved=move[1], moving=move[2], when=rng.choice(WHEN),
                     routine=routine[0], routineing=routine[2])
    return re.sub(r"\s+", " ", s).replace(" ?", "?").strip()


def with_filler(q: str, rng: random.Random) -> str:
    """A spoken filler on FILLER_RATE of the questions, chosen after the question is, so frames with
    few wordings do not get more fillers than others."""
    return rng.choice(FILLERS) + q[0].lower() + q[1:] if rng.random() < FILLER_RATE else q


def is_why(frame: str) -> bool:
    return frame.startswith(("Why", "How come"))


def generate() -> pd.DataFrame:
    rng = random.Random(SEED)
    rows = []
    for emotion, frames in FRAMES.items():
        why = [i for i, f in enumerate(frames) if is_why(f)]
        other = [i for i, f in enumerate(frames) if not is_why(f)]
        seen, per_frame = set(), {}
        for pool, quota in ((why, round(PER_EMOTION * WHY_SHARE)), (other, PER_EMOTION)):
            tries = 0
            while len(seen) < quota and tries < 100000:
                tries += 1
                i = rng.choice(pool)
                q = fill(frames[i], rng)
                if q not in seen and per_frame.get(i, 0) < MAX_PER_FRAME:
                    seen.add(q)
                    per_frame[i] = per_frame.get(i, 0) + 1
                    rows.append({"question": q, "emotion": emotion, "frame": f"{emotion}_{i:02d}", "is_why": pool is why})
    df = pd.DataFrame(rows)
    # a wording written for two emotions would teach a contradiction: keep neither
    clash = df.groupby("question").emotion.nunique()
    df = df[~df.question.isin(clash[clash > 1].index)].reset_index(drop=True)
    df["question"] = [with_filler(q, rng) for q in df.question]
    test = set()
    for emotion, g in df.groupby("emotion"):
        frames = {kind: sorted(set(g[g.is_why == kind].frame)) for kind in (True, False)}
        order = [rng.choice(frames[True]), rng.choice(frames[False])]
        rest = sorted(set(g.frame) - set(order))
        rng.shuffle(rest)
        n = 0
        for f in order + rest:
            if n >= TEST_PER_EMOTION:
                break
            test.add(f)
            n += int((g.frame == f).sum())
    df["split"] = ["test" if f in test else "train" for f in df.frame]
    return df.drop(columns="is_why")


def main() -> int:
    df = generate()
    df.to_csv(OUT, index=False)
    print(f"{len(df)} questions -> {OUT.name}")
    print(df.groupby(["emotion", "split"]).size().unstack())
    print("questions starting 'Why' / 'How come':",
          df[df.question.str.match(r"(\w+, )?([Ww]hy|[Hh]ow come)")].emotion.value_counts().to_dict())
    print("with a filler:", df[df.question.str.match("|".join(f.strip() for f in FILLERS))].emotion.value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
