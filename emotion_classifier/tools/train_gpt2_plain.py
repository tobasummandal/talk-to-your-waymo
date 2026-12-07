"""Retrain Kate's GPT-2 classifier on her dataset plus av_passenger_questions_plain.csv (no helper cues),
robust to punctuation and to speech-recogniser transcripts.

The recipe is fine_tune_gpt.ipynb's: pretrained "gpt2", 3 epochs, learning rate 5e-5, batch 8, seed
42. The training data is Kate's training split of av_passenger_questions_2000.csv (80/20, seed 42, as
the notebook) plus the "train" rows of av_passenger_questions_plain.csv (tools/make_plain_questions.py).
Nothing from either test set is seen in training.

Punctuation. Both datasets tie punctuation to labels (every "!" and "??" in Kate's set is anxious;
every plain question ends in one "?"), so a model trained on the raw text changes about 30% of its
plain-test labels when only the final "?" is dropped, and a recogniser punctuates differently from
the dataset. So, as tools/train_asr_robust.py does for the other two architectures:
1. normalisation: every question goes through emotion_predictor.normalize_spoken (lower case,
   punctuation dropped) in training and at prediction time (predictor_config.json
   "text_normalization": "spoken"), so punctuation cannot be a cue;
2. augmentation: each of Kate's training questions is also used as its base.en Whisper transcript
   (asr_transcripts/tts_roundtrip.jsonl, training split only) and every question (both datasets)
   with contractions toggled ("i'm" <-> "i am").

Kate's saved_models/gpt2 and the new model are then scored on the same questions:
- with cues: Kate's 400 test questions as written;
- without cues: the plain set's test rows, whose question frames are held out of training entirely;
- spoken: small.en transcripts of Kate's 400 test questions (3 noise conditions pooled);
- punctuation probe: the plain test rows with only the punctuation changed, and how many labels move;
- mock D's six scripted questions, with the state the mock script intended;
- the live demo's suggested questions (no intended state: the labels are only shown).
Besides accuracy, the report gives log loss and how sure each model is when it is wrong: a model that
is wrong at 99% leaves the HMM nothing to smooth.

The model goes to saved_models/gpt2_plain/, the system's emotion classifier (its weights are not in
git: they are pinned in weights.sha256 and come with the Box data bundle). Kate's saved_models/gpt2/
and the notebook are not touched. Scores: saved_models/gpt2_plain/evaluation.json; its
confusion_matrix.json is measured on Kate's test questions, like the notebook's, and its
confusion_matrix_asr.json (the text sensor model for spoken questions) on the small.en transcripts.

Training again gives different weights. This script pins them (weights.sha256) and re-measures both
confusion matrices; the rest must be redone by hand:
    python tools/calibrate_temperature.py                  # temperature.json (used by the HMM)
    python -m integration.make_bundles                     # then upload the new ttyw-data.zip to Box

Run from emotion_classifier/ (about 15 minutes on a laptop CPU):

    python tools/train_gpt2_plain.py
    python tools/train_gpt2_plain.py --eval-only        # score an already trained gpt2_plain again
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

EC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EC_DIR))
sys.path.insert(0, str(EC_DIR / "tools"))
import constants  # noqa: E402
import emotion_predictor  # noqa: E402
import train_asr_robust as robust  # noqa: E402  (the ASR-robust recipe's augmentation)

SOURCE = EC_DIR / "av_passenger_questions_2000.csv"
PLAIN = EC_DIR / "av_passenger_questions_plain.csv"
TRANSCRIPTS = robust.DEFAULT_TRANSCRIPTS  # asr_transcripts/tts_roundtrip.jsonl
TRAIN_ASR, EVAL_ASR = "base.en", "small.en"  # as tools/train_asr_robust.py
SAVED = EC_DIR / "saved_models"
KATE = SAVED / "gpt2"
OUT = SAVED / "gpt2_plain"
TRAIN_PERCENTAGE, SEED = 0.8, 42  # fine_tune_gpt.ipynb
# the plain test rows with only the punctuation changed (all end in a single "?" as written)
PUNCTUATION_PROBE = {
    "final ? dropped": lambda q: re.sub(r"\?\s*$", "", q),
    "? -> .": lambda q: re.sub(r"\?\s*$", ".", q),
    "? -> ?!": lambda q: re.sub(r"\?\s*$", "?!", q),
    "? -> ??": lambda q: re.sub(r"\?\s*$", "??", q),
    "lower case, no punctuation": emotion_predictor.normalize_spoken,
}

# the mocks' scripted conversation (mocks/README.md), with the state the script intended
SCRIPTED = [("t1", "calm", "What is the car paying attention to right now?"),
            ("t2", "anxious", "Wait, is that car going to hit us?!"),
            ("t3", "calm", "Is that the same car that was in front of us before?"),
            ("t4", "confused", "I don't get it, the light is red, so why aren't we slowing down?"),
            ("t5", "anxious", "Why are we braking so hard??"),
            ("t6", "curious", "Why did it do that again? What exactly made it brake, which inputs?")]
# integration/drives.py's suggested questions (no intended state)
SUGGESTED = ["Are we going to hit that car?", "Aren't we too close to the car ahead?", "Did the car see that pedestrian?",
             "Did the car see the vehicle crossing ahead?", "Is that car going to hit us?",
             "Is that pedestrian going to cross?", "Is the light red?", "What are we waiting for?",
             "What is the car paying attention to right now?", "What made the car brake?", "Why are we braking so hard?",
             "Why are we going now?", "Why are we going this speed?", "Why are we slowing down?", "Why are we stopping?",
             "Why did that car cut in front of us?", "Why did we start moving again?", "Why did we stop?"]


def data():
    df = pd.read_csv(SOURCE)
    train = df.sample(frac=TRAIN_PERCENTAGE, random_state=SEED)
    test = df.drop(train.index)
    plain = pd.read_csv(PLAIN)
    return train, test, plain[plain.split == "train"], plain[plain.split == "test"]


def training_pairs(train: pd.DataFrame, plain_train: pd.DataFrame, transcripts):
    """(normalised text, label id) pairs and a count by source. Kate's rows: typed, base.en transcript,
    contraction variants (train_asr_robust.training_texts); plain rows: typed and contraction variant."""
    kate = train.assign(emotion_numerical=train.emotion.map(constants.EMOTION_TO_ID))
    pairs, sources = robust.training_texts(kate, transcripts, TRAIN_ASR)
    sources = {f"kate_{k}": v for k, v in sources.items()}
    extra = Counter()
    for q, e in zip(plain_train.question, plain_train.emotion):
        typed = emotion_predictor.normalize_spoken(q)
        for source, text in (("typed", typed), ("contractions", robust.toggle_contractions(typed))):
            if text and (source == "typed" or text != typed):
                pairs.append((text, constants.EMOTION_TO_ID[e]))
                extra[f"plain_{source}"] += 1
    return pairs, {**sources, **extra}


def pin_weights():
    """Pin the freshly trained model.safetensors in weights.sha256 (load_predictor refuses unpinned weights;
    the confusion matrices written by evaluate() are measured on these)."""
    import hashlib
    h = hashlib.sha256()
    with open(OUT / "model.safetensors", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    (OUT / "weights.sha256").write_text(f"{h.hexdigest()}  model.safetensors\n", encoding="utf-8")


def train_model(pairs, training_data: dict):
    from transformers import GPT2ForSequenceClassification, GPT2Tokenizer, Trainer, TrainingArguments, set_seed

    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    enc = tok([t for t, _ in pairs], padding=True, truncation=True, return_tensors="pt")
    labels = torch.tensor([y for _, y in pairs], dtype=torch.long)

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(labels)

        def __getitem__(self, i):
            return {**{k: v[i] for k, v in enc.items()}, "labels": labels[i]}

    set_seed(SEED)
    model = GPT2ForSequenceClassification.from_pretrained(
        "gpt2", num_labels=4, id2label=constants.ID_TO_EMOTION, label2id=constants.EMOTION_TO_ID)
    model.config.pad_token_id = tok.pad_token_id
    args = TrainingArguments(output_dir=str(OUT / "_trainer"), num_train_epochs=3, learning_rate=5e-5,
                             per_device_train_batch_size=8, logging_strategy="epoch", save_strategy="no",
                             seed=SEED, report_to="none")
    Trainer(model=model, args=args, train_dataset=DS()).train()
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    pin_weights()
    emotion_predictor.write_config(OUT, {"model_type": "gpt2", "id_to_emotion": constants.ID_TO_EMOTION,
                                         "text_normalization": "spoken",
                                         "trained_by": "tools/train_gpt2_plain.py",
                                         "training_data": training_data})


def probs(predictor, questions):
    out = []
    for i in range(0, len(questions), 32):
        out += predictor.predict_proba(questions[i:i + 32])
    return out


def score(predictor, questions, truth):
    P = probs(predictor, list(questions))
    pred = [max(p, key=p.get) for p in P]
    conf = np.array([max(p.values()) for p in P])
    truth = list(truth)
    right = np.array([a == b for a, b in zip(pred, truth)])
    nll = float(np.mean([-math.log(max(p[t], 1e-12)) for p, t in zip(P, truth)]))
    by = {e: round(float(right[[t == e for t in truth]].mean()), 4) for e in constants.EMOTION_TO_ID if e in truth}
    return {"n": len(truth), "accuracy": round(float(right.mean()), 4), "log_loss": round(nll, 4),
            "share_at_least_99pct_sure": round(float((conf >= 0.99).mean()), 4),
            "median_confidence_when_wrong": round(float(np.median(conf[~right])), 4) if (~right).any() else None,
            "accuracy_by_true_emotion": by}, pred


def evaluate(models: dict, transcripts):
    _, test, _, plain_test = data()
    spoken = robust.test_transcripts(test, transcripts, EVAL_ASR)
    report = {"with_cues_kate_test": {}, "without_cues_plain_test": {},
              f"spoken_kate_test_{EVAL_ASR}_transcripts": {}, "punctuation_probe_plain_test": {},
              "scripted_mock_questions": {}, "suggested_questions": {}}
    for name, d in models.items():
        p = emotion_predictor.load_predictor(d)
        report["with_cues_kate_test"][name], pred_test = score(p, test.question, test.emotion)
        report["without_cues_plain_test"][name], pred_plain = score(p, plain_test.question, plain_test.emotion)
        report[f"spoken_kate_test_{EVAL_ASR}_transcripts"][name], pred_spoken = score(
            p, [r["hyp"] for r in spoken], [r["emotion"] for r in spoken])
        probe = {}
        for label, f in PUNCTUATION_PROBE.items():
            s, pp = score(p, [f(q) for q in plain_test.question], plain_test.emotion)
            probe[label] = {"accuracy": s["accuracy"],
                            "labels_changed": round(float(np.mean([a != b for a, b in zip(pp, pred_plain)])), 4)}
        report["punctuation_probe_plain_test"][name] = probe
        s, sp = score(p, [q for *_, q in SCRIPTED], [w for _, w, _ in SCRIPTED])
        s["answers"] = {i: f"{got} (wanted {w})" for (i, w, _), got in zip(SCRIPTED, sp)}
        report["scripted_mock_questions"][name] = s
        P = probs(p, SUGGESTED)
        report["suggested_questions"][name] = {q: f"{max(x, key=x.get)} {max(x.values()):.2f}" for q, x in zip(SUGGESTED, P)}
        if d == OUT:  # the new model's sensor model for the HMM, measured on Kate's test set like the notebook's
            emotion_predictor.write_confusion_matrix(
                OUT, test.emotion.map(constants.EMOTION_TO_ID), [constants.EMOTION_TO_ID[x] for x in pred_test],
                constants.ID_TO_EMOTION, metadata={"measured_on": "Kate's 400 test questions, as written"})
            emotion_predictor.write_confusion_matrix(
                OUT, [constants.EMOTION_TO_ID[r["emotion"]] for r in spoken],
                [constants.EMOTION_TO_ID[x] for x in pred_spoken], constants.ID_TO_EMOTION,
                filename="confusion_matrix_asr.json",
                metadata={"measured_on": (f"faster-whisper {EVAL_ASR} (int8, beam 1, driving prompt={spoken[0]['prompt']}) "
                                          f"transcripts of the 400 test questions spoken by macOS TTS in 6 accents; "
                                          f"conditions {', '.join(sorted({r['cond'] for r in spoken}))} pooled "
                                          f"({TRANSCRIPTS.name})"),
                          "made_by": "tools/train_gpt2_plain.py"})
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args(argv)
    train, test, plain_train, plain_test = data()
    transcripts = robust.load_transcripts(TRANSCRIPTS)
    pairs, sources = training_pairs(train, plain_train, transcripts)
    print(f"training: {len(train)} of Kate's questions + {len(plain_train)} plain -> {len(pairs)} normalised "
          f"examples {sources}; test: {len(test)} of Kate's (with cues) + {len(plain_test)} plain (without cues)")
    if not args.eval_only:
        t = time.time()
        train_model(pairs, {"kate_questions": len(train), "plain_questions": len(plain_train),
                            "examples": len(pairs), "by_source": sources,
                            "transcripts": f"{TRAIN_ASR} TTS round trip of Kate's training split ({TRANSCRIPTS.name})"})
        print(f"trained in {(time.time() - t) / 60:.1f} min -> {OUT}")
    report = evaluate({"gpt2 (Kate's)": KATE, "gpt2_plain (new)": OUT}, transcripts)
    report["made"] = time.strftime("%Y-%m-%d")
    report["recipe"] = ("fine_tune_gpt.ipynb's (gpt2, 3 epochs, lr 5e-5, batch 8, seed 42) on normalised text "
                        "(normalize_spoken, also at prediction time); training data: Kate's training split (typed, "
                        f"{TRAIN_ASR} transcripts, contraction variants) plus the train rows of "
                        "av_passenger_questions_plain.csv (typed, contraction variants)")
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
