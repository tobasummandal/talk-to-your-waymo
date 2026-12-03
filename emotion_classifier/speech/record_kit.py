"""Team recording kit: record yourself acting each passenger state, push-to-talk, with a labelled manifest.

Optional. The team decided not to record (a real rider has no voice sample on file), so the shipped
voice settings come from open acted corpora (speech/open_corpora.py). If anyone does record, these
recordings measure the voice channel's sensor model on the demo's own microphone
(speech/build_arousal_sensor.py); TTS can't, because synthetic voices carry no emotion (design doc
5.2). The only speakers are the three team
members, recording themselves for this class demo; recordings stay on the recording laptop
(emotion_classifier/recordings/ is gitignored) and can be deleted at any time.

Per speaker, by default (about 30-40 minutes):
  1. a consent line, read aloud and recorded (and typed confirmation);
  2. baseline: 5 neutral sentences in your ordinary voice (the speaker's voice baseline);
  3. congruent: 40 questions per state, each read the way its label says (calm, curious, anxious,
     confused), questions drawn from the dataset with that label, different for each speaker
     (held-out test questions first, so the text classifiers never trained on them);
  4. incongruent: 10 calm-worded questions read anxiously and 10 anxious-worded ones read calmly
     (the case the words alone can't see).

Run from emotion_classifier/, one speaker at a time (needs a microphone; `pip install sounddevice`):

    python -m speech.record_kit --speaker justin --speaker-index 0
    python -m speech.record_kit --speaker kate --speaker-index 1 --condition parked
    python -m speech.record_kit --speaker justin --speaker-index 0 --per-state 10   # a short session

Press Enter to start talking and Enter again to stop; then keep, retake, skip or quit. Quitting is
safe: run the same command again to continue where you stopped. Never record while driving.
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "speech"

from .audio import SAMPLE_RATE, write_wav  # noqa: E402

EC_DIR = Path(__file__).resolve().parents[1]
DATA_CSV = EC_DIR / "av_passenger_questions_2000.csv"
DEFAULT_OUT = EC_DIR / "recordings"
STATES = ["calm", "curious", "anxious", "confused"]
SEED = 42

CONSENT_LINE = ("I, {speaker}, agree to record my voice for the talk-to-your-waymo class demo. "
                "I can stop at any time and ask for my recordings to be deleted.")
BASELINE_SENTENCES = [
    "The car is driving down a quiet street on a weekday afternoon.",
    "There is a bus stop on the corner next to the library.",
    "We passed three traffic lights and a small park.",
    "The weather today is mild, with a few clouds.",
    "This ride should take about fifteen minutes.",
]
HOW_TO_READ = {
    "calm": "relaxed and unhurried, as if you are just making conversation",
    "curious": "interested and engaged, as if you really want to know how the car works",
    "anxious": "worried and tense, as if the car just did something that scared you",
    "confused": "puzzled, as if what the car did makes no sense to you",
}


def question_pools(seed=SEED):
    """Per state: held-out test questions first, then training questions, each shuffled with `seed`."""
    import pandas as pd

    df = pd.read_csv(DATA_CSV)
    train = df.sample(frac=0.8, random_state=42)
    test = df.drop(train.index)
    pools = {}
    for state in STATES:
        rng = random.Random(f"{seed}/{state}")
        parts = []
        for split, part in (("test", test), ("train", train)):
            rows = [(split, int(i), q) for i, q in part.loc[part["emotion"] == state, "question"].items()]
            rng.shuffle(rows)
            parts += rows
        pools[state] = parts
    return pools


def build_plan(speaker, speaker_index, per_state=40, incongruent=10, n_baseline=5, n_speakers=3, seed=SEED):
    """The ordered list of clips for one speaker. Speakers with different indexes get disjoint
    questions as long as n_speakers * (per_state + incongruent) fits in a state's pool."""
    pools = question_pools(seed)
    plan = [{"clip_id": "consent", "set": "consent", "target_state": None, "word_label": None,
             "text": CONSENT_LINE.format(speaker=speaker), "source_split": None, "source_row": None}]
    for i, sentence in enumerate(BASELINE_SENTENCES[:n_baseline]):
        plan.append({"clip_id": f"baseline_{i:02d}", "set": "baseline", "target_state": "calm", "word_label": None,
                     "text": sentence, "source_split": None, "source_row": None})
    stride = per_state + incongruent
    for state in STATES:
        pool = pools[state]
        start = (speaker_index % n_speakers) * stride
        for k in range(per_state):
            split, row, q = pool[(start + k) % len(pool)]
            plan.append({"clip_id": f"{state}_{k:03d}", "set": "congruent", "target_state": state, "word_label": state,
                         "text": q, "source_split": split, "source_row": row})
    for words, voice in (("calm", "anxious"), ("anxious", "calm")):
        pool = pools[words]
        start = (speaker_index % n_speakers) * stride + per_state
        for k in range(incongruent):
            split, row, q = pool[(start + k) % len(pool)]
            plan.append({"clip_id": f"incongruent_{words}_as_{voice}_{k:02d}", "set": "incongruent",
                         "target_state": voice, "word_label": words, "text": q,
                         "source_split": split, "source_row": row})
    return plan


class PushToTalk:
    """Records from the default microphone between two presses of Enter."""

    def __init__(self, device=None):
        import sounddevice as sd

        self.sd = sd
        self.device = device

    def record(self):
        chunks = []
        stream = self.sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=self.device,
                                     callback=lambda data, frames, t, status: chunks.append(data.copy()))
        input("   [Enter] to start talking ")
        with stream:
            input("   recording... [Enter] to stop ")
        return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, dtype=np.float32)


def load_manifest(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def run_session(speaker, plan, out_dir, condition, recorder, ask=input, say=print):
    """Walk the plan, skipping clips already kept; append each kept clip to manifest.jsonl."""
    speaker_dir = Path(out_dir) / speaker
    speaker_dir.mkdir(parents=True, exist_ok=True)
    manifest = speaker_dir / "manifest.jsonl"
    done = {r["clip_id"] for r in load_manifest(manifest)}
    todo = [p for p in plan if p["clip_id"] not in done]
    say(f"{len(plan) - len(todo)} of {len(plan)} clips already recorded for {speaker}; {len(todo)} to go.")
    current = None
    for n, item in enumerate(todo, 1):
        if item["set"] != current:
            current = item["set"]
            say({"consent": "\n== Consent: read this line aloud.",
                 "baseline": "\n== Baseline: read these in your ordinary, neutral voice.",
                 "congruent": "\n== Questions: read each the way its label says.",
                 "incongruent": "\n== Mismatched: read each in the voice shown, whatever the words say."}[current])
        if item["target_state"] and item["set"] != "baseline":
            say(f"\n[{n}/{len(todo)}] read as {item['target_state'].upper()}: {HOW_TO_READ[item['target_state']]}")
        else:
            say(f"\n[{n}/{len(todo)}]")
        say(f'   "{item["text"]}"')
        while True:
            audio = recorder.record()
            dur = len(audio) / SAMPLE_RATE
            peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
            note = " (very quiet: move closer?)" if peak < 0.05 else (" (clipping: move back?)" if peak > 0.99 else "")
            choice = ask(f"   {dur:.1f} s{note}. [k]eep / [r]etake / [s]kip / [q]uit: ").strip().lower() or "k"
            if choice in ("q", "quit"):
                say("Stopped. Run the same command to continue.")
                return manifest
            if choice in ("s", "skip"):
                break
            if choice in ("k", "keep") and dur >= 0.5:
                rating = None
                if item["set"] in ("congruent", "incongruent"):
                    r = ask("   how well did that come out, 1 (not at all) to 5 (very)? [Enter to skip] ").strip()
                    rating = int(r) if r in {"1", "2", "3", "4", "5"} else None
                rel = Path(f"{item['clip_id']}.wav")
                write_wav(speaker_dir / rel, audio)
                record = {**item, "speaker": speaker, "file": str(rel), "condition": condition,
                          "self_rating": rating, "duration_s": round(dur, 2), "sample_rate": SAMPLE_RATE,
                          "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                with open(manifest, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                break
            if choice in ("k", "keep"):
                say("   too short to keep; try again.")
    say(f"\nDone: {manifest}")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", required=True, help="a short name, used as the folder name")
    ap.add_argument("--speaker-index", type=int, required=True,
                    help="0, 1 or 2: gives each team member different questions")
    ap.add_argument("--per-state", type=int, default=40)
    ap.add_argument("--incongruent", type=int, default=10, help="per direction (calm words read anxiously, and back)")
    ap.add_argument("--baseline", type=int, default=5, help="neutral baseline sentences")
    ap.add_argument("--condition", default="room", choices=["room", "parked", "moving-passenger"],
                    help="where you are recording (never record as the driver)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", help="input device (see `python -m sounddevice`)")
    args = ap.parse_args(argv)

    print(__doc__.split("Run from")[0])
    print("Consent: " + CONSENT_LINE.format(speaker=args.speaker))
    if input(f"Type your speaker name ({args.speaker}) to agree, anything else to stop: ").strip() != args.speaker:
        raise SystemExit("Not recording.")
    plan = build_plan(args.speaker, args.speaker_index, args.per_state, args.incongruent, args.baseline)
    recorder = PushToTalk(device=args.device)
    t = time.time()
    run_session(args.speaker, plan, args.out_dir, args.condition, recorder)
    print(f"Session time {(time.time() - t) / 60:.0f} min. Next: python -m speech.build_arousal_sensor "
          f"{args.out_dir}/*/manifest.jsonl")


if __name__ == "__main__":
    main()
