"""Retrain the bag-of-words and transformer-encoder classifiers to read speech-recogniser transcripts.

Kate's transformer encoder loses 3-5.5 points on Whisper transcripts of its own test questions, and
most of the flips have identical words: the recogniser punctuates differently ("X, why ...?" for the
dataset's "X. Why ...?", no "!"), and the model learned the dataset's punctuation as a cue (design
doc 5.1). This script trains the same architectures with the same hyperparameters and seed (42) as
the notebooks, but:

1. normalisation: every question goes through emotion_predictor.normalize_spoken (lower case,
   punctuation dropped) in training and at prediction time (predictor_config.json
   "text_normalization": "spoken"), so typed and transcribed questions look the same;
2. augmentation: each training question is used as typed, as one Whisper transcript of its TTS
   audio (tools/asr_roundtrip.py on the training split, one noise condition per question), and
   with contractions expanded or contracted ("i'm" <-> "i am"), which recognisers write either way.

The test split is untouched: the new models are scored on the same 400 typed test questions
(confusion_matrix.json) and on their TTS -> Whisper transcripts (confusion_matrix_asr.json, the
text sensor model for spoken questions). Results go to NEW folders, saved_models/bag_of_words_asr/
and saved_models/transformer_encoder_asr/; Kate's models and notebooks are not touched.

Run from emotion_classifier/ (a few minutes on a laptop CPU):

    python tools/train_asr_robust.py                       # both models
    python tools/train_asr_robust.py --models bag_of_words --transcripts asr_transcripts/tts_roundtrip.jsonl

Experiments (keep them out of saved_models/ with --out-root):

    python tools/train_asr_robust.py --models transformer_encoder --out-root /tmp/abl --suffix _s1 --seed 1
    python tools/train_asr_robust.py --models transformer_encoder --out-root /tmp/abl --suffix _orig --texts typed-original

--seed changes model initialisation and batch order only; the train/test split stays Kate's. The
training loop is not bit-identical to the notebook's: --texts typed-original at seed 42 scores 83.5%
on the typed test questions (the notebook's saved model: 85.5%; seeds 1 and 2: 86.5%, 84.75%).
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

EC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EC_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import constants  # noqa: E402
import emotion_predictor as ep  # noqa: E402

DATA_CSV = EC_DIR / "av_passenger_questions_2000.csv"
SAVED_MODELS = EC_DIR / "saved_models"
DEFAULT_TRANSCRIPTS = EC_DIR / "asr_transcripts" / "tts_roundtrip.jsonl"
SEED = 42        # model initialisation and batch order (--seed)
SPLIT_SEED = 42  # Kate's train/test split; fixed, so every model is scored on the same 400 test questions
TRAIN_PERCENTAGE = 0.8
TRAINED_BY = "tools/train_asr_robust.py"

# Recognisers write these either way; both forms are seen in training (on normalised text)
CONTRACTIONS = {
    "i'm": "i am", "i'd": "i would", "i've": "i have", "i'll": "i will", "we're": "we are", "we'll": "we will",
    "you're": "you are", "you've": "you have", "it's": "it is", "that's": "that is", "what's": "what is",
    "there's": "there is", "don't": "do not", "doesn't": "does not", "didn't": "did not", "isn't": "is not",
    "aren't": "are not", "can't": "cannot", "couldn't": "could not", "wouldn't": "would not",
    "shouldn't": "should not", "won't": "will not", "let's": "let us", "how's": "how is", "where's": "where is",
}
EXPANSIONS = {v: k for k, v in CONTRACTIONS.items()}


def toggle_contractions(text):
    """Normalised text with every contraction expanded, or (if there were none) common pairs contracted."""
    words = text.split()
    if any(w in CONTRACTIONS for w in words):
        return " ".join(CONTRACTIONS.get(w, w) for w in words)
    out = text
    for long, short in EXPANSIONS.items():
        out = re.sub(rf"\b{long}\b", short, out)
    return out


def load_split():
    df = pd.read_csv(DATA_CSV)
    df["emotion_numerical"] = df["emotion"].map(constants.EMOTION_TO_ID)
    train_df = df.sample(frac=TRAIN_PERCENTAGE, random_state=SPLIT_SEED)
    test_df = df.drop(train_df.index)
    return train_df, test_df


def load_transcripts(path):
    if not Path(path).exists():
        raise SystemExit(f"No transcripts at {path}. Make them with tools/asr_roundtrip.py "
                         "(--split train ... and --split test ..., then --export).")
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def training_texts(train_df, transcripts, train_asr):
    """(normalised text, label) pairs: typed, transcript, contraction variant; duplicates dropped."""
    by_row = {}
    for r in transcripts:
        if r["split"] == "train" and r["asr"] == train_asr:
            by_row.setdefault(r["row"], []).append(r["hyp"])
    pairs, sources = [], Counter()
    for row, r in train_df.iterrows():
        label = int(r["emotion_numerical"])
        seen = set()
        candidates = [("typed", ep.normalize_spoken(r["question"]))]
        candidates += [("transcript", ep.normalize_spoken(h)) for h in by_row.get(row, [])]
        candidates += [("contractions", toggle_contractions(t)) for _, t in list(candidates)]
        for source, text in candidates:
            if text and text not in seen:
                seen.add(text)
                pairs.append((text, label))
                sources[source] += 1
    return pairs, dict(sources)


def test_transcripts(test_df, transcripts, eval_asr):
    rows = [r for r in transcripts if r["split"] == "test" and r["asr"] == eval_asr]
    if not rows:
        raise SystemExit(f"No test-split transcripts for {eval_asr} in the transcripts file.")
    test_rows = set(test_df.index)
    assert all(r["row"] in test_rows for r in rows), "test transcripts must come from the test split"
    return rows


# ---------------------------------------------------------------- bag of words (as bag_of_words.ipynb)
def train_bag_of_words(pairs, out_dir):
    import joblib
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from sklearn.feature_extraction.text import TfidfVectorizer

    for resource, name in [("corpora/stopwords", "stopwords"), ("tokenizers/punkt_tab", "punkt_tab")]:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(name, quiet=True)
    stop_words = set(stopwords.words("english"))

    def preprocess(text):
        return " ".join(w for w in word_tokenize(text.lower()) if w.isalnum() and w not in stop_words)

    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform([preprocess(t) for t, _ in pairs])
    y = torch.tensor([label for _, label in pairs], dtype=torch.long)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    model = ep.VectorClassifierMLP(X.shape[1], 128, len(constants.EMOTION_TO_ID))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    X_train = torch.tensor(X.toarray(), dtype=torch.float32)
    for _ in range(100):
        optimizer.zero_grad()
        loss = criterion(model(X_train), y)
        loss.backward()
        optimizer.step()
    torch.use_deterministic_algorithms(False)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    joblib.dump(vectorizer, out_dir / "tfidf_vectorizer.joblib")
    return {"model_type": "bag_of_words", "input_dim": int(X.shape[1]), "hidden_dim": 128,
            "num_classes": len(constants.EMOTION_TO_ID)}


# ---------------------------------------------------------------- transformer encoder (as transformer_encoder.ipynb)
def train_transformer(pairs, out_dir, epochs=15, lr=1e-4, batch_size=4):
    from torch.utils.data import DataLoader

    counter = Counter()
    for text, _ in pairs:
        counter.update(ep.basic_tokenizer(text))
    specials = ["<pad>", "<unk>"]
    itos = specials + [t for t, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])) if t not in specials]
    stoi = {t: i for i, t in enumerate(itos)}
    pad_idx, unk_idx = stoi["<pad>"], stoi["<unk>"]

    data = [([stoi.get(t, unk_idx) for t in ep.basic_tokenizer(text)], label) for text, label in pairs]

    def collate(batch):
        seqs, labels = zip(*batch)
        n = max(len(s) for s in seqs)
        return (torch.tensor([s + [pad_idx] * (n - len(s)) for s in seqs], dtype=torch.long),
                torch.tensor(labels, dtype=torch.long))

    torch.manual_seed(SEED)
    config = {"d_model": 300, "nhead": 4, "d_ff": 50, "N": 6, "dropout": 0.1}
    model = ep.TransformerEncoderModel(len(itos), num_classes=len(constants.EMOTION_TO_ID), pad_idx=pad_idx, **config)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    loader = DataLoader(data, batch_size=batch_size, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(SEED))
    for epoch in range(epochs):
        model.train()
        total, correct = 0.0, 0
        for x, y in loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            total += loss.item()
            correct += (logits.argmax(dim=1) == y).sum().item()
        print(f"  epoch {epoch + 1}/{epochs}: loss {total / len(loader):.3f}, train accuracy {correct / len(data):.3f}",
              flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    with open(out_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump({"itos": itos, "pad_idx": pad_idx, "unk_idx": unk_idx}, f)
    return {"model_type": "transformer_encoder", **config, "num_classes": len(constants.EMOTION_TO_ID)}


TRAINERS = {"bag_of_words": train_bag_of_words, "transformer_encoder": train_transformer}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(TRAINERS), default=list(TRAINERS))
    ap.add_argument("--transcripts", type=Path, default=DEFAULT_TRANSCRIPTS)
    ap.add_argument("--train-asr", default="base.en", help="recogniser whose training-split transcripts augment training")
    ap.add_argument("--eval-asr", default="small.en", help="recogniser whose test-split transcripts give confusion_matrix_asr.json")
    ap.add_argument("--suffix", default="_asr", help="new folder = <out-root>/<model><suffix>")
    ap.add_argument("--out-root", type=Path, default=SAVED_MODELS,
                    help="where the new model folders go (default saved_models/; point it elsewhere for experiments)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--texts", choices=["augmented", "typed-normalized", "typed-original"], default="augmented",
                    help="ablations: augmented (default: typed + transcripts + contraction variants, normalised); "
                         "typed-normalized (typed questions only, normalised); typed-original (the notebooks' "
                         "training texts, no normalisation)")
    args = ap.parse_args(argv)
    globals()["SEED"] = args.seed

    train_df, test_df = load_split()
    transcripts = load_transcripts(args.transcripts)
    if args.texts == "augmented":
        pairs, sources = training_texts(train_df, transcripts, args.train_asr)
    else:
        norm = ep.normalize_spoken if args.texts == "typed-normalized" else (lambda q: q)
        pairs = [(norm(q), int(y)) for q, y in zip(train_df["question"], train_df["emotion_numerical"])]
        sources = {"typed": len(pairs)}
    test_asr = test_transcripts(test_df, transcripts, args.eval_asr)
    print(f"training texts: {len(pairs)} {sources}; test: {len(test_df)} typed + {len(test_asr)} transcripts")

    y_true_typed = [int(v) for v in test_df["emotion_numerical"]]
    y_true_asr = [constants.EMOTION_TO_ID[r["emotion"]] for r in test_asr]
    conds = sorted({r["cond"] for r in test_asr})
    for name in args.models:
        out_dir = args.out_root / f"{name}{args.suffix}"
        if out_dir.resolve() == (SAVED_MODELS / name).resolve():
            raise SystemExit("Refusing to overwrite one of the notebooks' models; use a non-empty --suffix.")
        print(f"\n== {name} -> {out_dir} (seed {args.seed}, {args.texts})", flush=True)
        t = time.perf_counter()
        config = TRAINERS[name](pairs, out_dir)
        config.update({
            "id_to_emotion": constants.ID_TO_EMOTION,
            "text_normalization": "none" if args.texts == "typed-original" else "spoken",
            "trained_by": TRAINED_BY,
            "seed": args.seed,
            "training_data": {"typed_questions": int(len(train_df)), "examples": len(pairs), "by_source": sources,
                              "texts": args.texts,
                              "transcripts": (f"{args.train_asr} TTS round trip of the training split ({args.transcripts.name})"
                                              if args.texts == "augmented" else None)},
        })
        ep.write_config(out_dir, config)
        predictor = ep.load_predictor(out_dir)
        to_ids = lambda labels: [constants.EMOTION_TO_ID[e] for e in labels]  # noqa: E731
        pred_typed = to_ids(predictor.predict(test_df["question"].tolist()))
        pred_asr = to_ids(predictor.predict([r["hyp"] for r in test_asr]))
        ep.write_confusion_matrix(out_dir, y_true_typed, pred_typed, constants.ID_TO_EMOTION,
                                  metadata={"measured_on": "the 400 typed test questions (Kate's split)"})
        ep.write_confusion_matrix(out_dir, y_true_asr, pred_asr, constants.ID_TO_EMOTION, filename="confusion_matrix_asr.json",
                                  metadata={"measured_on": (f"faster-whisper {args.eval_asr} transcripts of the 400 test "
                                                            f"questions spoken by macOS TTS in 6 accents; conditions "
                                                            f"{', '.join(conds)} pooled"),
                                            "made_by": TRAINED_BY})
        acc = lambda p, y: np.mean([a == b for a, b in zip(p, y)])  # noqa: E731
        print(f"  {time.perf_counter() - t:.0f} s; accuracy typed {acc(pred_typed, y_true_typed):.2%}, "
              f"on {args.eval_asr} transcripts {acc(pred_asr, y_true_asr):.2%}")


if __name__ == "__main__":
    main()
