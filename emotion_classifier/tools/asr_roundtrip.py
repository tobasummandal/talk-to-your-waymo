"""TTS -> speech recogniser -> text classifier: do the classifiers survive being spoken?

Speaks the dataset's questions with macOS `say` (six English accents), transcribes them with
faster-whisper clean and with brown (1/f^2) noise mixed in at 10 dB and 0 dB SNR, then scores the saved
classifiers on the transcripts against the typed questions (design doc section 5.1). It also runs the
punctuation probe: the same classifiers on the typed questions with only the punctuation changed,
which shows the transformer encoder's drop comes from punctuation, not from recognition errors.

Run from emotion_classifier/ (macOS only for the TTS step; every stage is cached in --work-dir,
which should be outside the repository because it holds the audio):

    python tools/asr_roundtrip.py --work-dir /tmp/roundtrip                        # test split, small.en
    python tools/asr_roundtrip.py --work-dir /tmp/roundtrip --asr base.en small.en
    python tools/asr_roundtrip.py --work-dir /tmp/roundtrip --split train --asr base.en --rotate-conditions
    python tools/asr_roundtrip.py --work-dir /tmp/roundtrip --write-asr-matrix small.en \\
        --models bag_of_words transformer_encoder bag_of_words_asr transformer_encoder_asr

--write-asr-matrix writes saved_models/<model>/confusion_matrix_asr.json (the text sensor model for
spoken questions) from the test-split transcripts of that recogniser, all noise conditions pooled. It
never touches a model's confusion_matrix.json. --export copies the transcripts (text only, no audio)
to a JSONL file, e.g. asr_transcripts/tts_roundtrip.jsonl, which tools/train_asr_robust.py reads.

Synthetic voices are clear and steady, so the word error rates here are a floor, not an estimate of
in-car recognition; and TTS carries no emotion, so this checks the text channel only.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EC_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import constants  # noqa: E402
from emotion_predictor import ModelNotAvailableError, load_predictor, write_confusion_matrix  # noqa: E402

DATA_CSV = EC_DIR / "av_passenger_questions_2000.csv"
SAVED_MODELS = EC_DIR / "saved_models"
VOICES = ["Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tessa"]  # en-US, en-GB, en-AU, en-IE, en-IN, en-ZA
CONDITIONS = {"clean": None, "brown_snr10": 10.0, "brown_snr0": 0.0}
DEFAULT_MODELS = ["bag_of_words", "transformer_encoder", "gpt2", "bag_of_words_asr", "transformer_encoder_asr"]


# ------------------------------------------------------------------ data
def split_table():
    """Kate's split (df.sample(frac=0.8, random_state=42)), with a stable id and a TTS voice per row."""
    df = pd.read_csv(DATA_CSV)
    train = df.sample(frac=0.8, random_state=42)
    test = df.drop(train.index)
    rows = []
    for split, part in (("test", test), ("train", train)):
        for i, (row, r) in enumerate(part.iterrows()):
            rows.append({"id": f"{split[:2]}{i:04d}", "row": int(row), "split": split,
                         "voice": VOICES[i % len(VOICES)], "emotion": r["emotion"], "question": r["question"]})
    return rows


def tts(rows, wav_dir, jobs=6):
    """macOS `say` straight to 16 kHz 16-bit WAV. Skips clips that already exist."""
    wav_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (wav_dir / f"{r['id']}.wav").exists()]

    def job(r):
        out = wav_dir / f"{r['id']}.wav"
        tmp = out.with_suffix(".part.wav")
        for _ in range(3):  # `say` occasionally hangs; retry
            try:
                subprocess.run(["say", "-v", r["voice"], "-o", str(tmp), "--data-format=LEI16@16000", "--", r["question"]],
                               check=True, timeout=60)
                tmp.rename(out)
                return
            except subprocess.TimeoutExpired:
                continue
        raise RuntimeError(f"`say` failed for {r['id']}")

    if todo:
        print(f"TTS: {len(todo)} clips -> {wav_dir}", flush=True)
        with ThreadPoolExecutor(jobs) as ex:
            list(ex.map(job, todo))


def brown_noise(n, rng):
    x = np.cumsum(rng.standard_normal(n))
    x = x - np.convolve(x, np.ones(1601) / 1601, mode="same")  # remove slow drift (~10 Hz high-pass)
    return x / (np.std(x) + 1e-9)


def mix(speech, snr_db, seed):
    """Brown noise as a crude stand-in for low-frequency road rumble (not a cabin recording)."""
    if snr_db is None:
        return speech
    noise = brown_noise(len(speech), np.random.default_rng(seed))
    noise *= np.sqrt(np.mean(speech ** 2) / (10 ** (snr_db / 10)))
    y = speech + noise
    return (y / max(1.0, np.max(np.abs(y)))).astype(np.float32)


def transcribe(rows, wav_dir, out_path, asr_models, conditions, rotate, prompt, threads):
    """Append transcripts to out_path (JSONL), skipping (asr, cond, id) already done."""
    import soundfile as sf

    from speech.transcriber import Transcriber

    done = set()
    if out_path.exists():
        done = {(r["asr"], r["cond"], r["id"]) for r in map(json.loads, open(out_path, encoding="utf-8"))}
    with open(out_path, "a", encoding="utf-8") as out:
        for asr in asr_models:
            jobs = []
            for i, r in enumerate(rows):
                conds = [conditions[i % len(conditions)]] if rotate else conditions
                jobs += [(r, c) for c in conds if (asr, c, r["id"]) not in done]
            if not jobs:
                continue
            transcriber = Transcriber(asr, cpu_threads=threads, initial_prompt="auto" if prompt else None)
            print(f"ASR {asr}: {len(jobs)} transcriptions", flush=True)
            for k, (r, cond) in enumerate(jobs, 1):
                speech, sr = sf.read(wav_dir / f"{r['id']}.wav", dtype="float32")
                assert sr == 16000, f"{r['id']}: {sr} Hz"
                seed = int(hashlib.sha256(f"{r['id']}/{cond}".encode()).hexdigest()[:8], 16)
                audio = mix(speech, CONDITIONS[cond], seed)
                t = time.perf_counter()
                result = transcriber.transcribe(audio)
                out.write(json.dumps({"asr": asr, "cond": cond, "prompt": bool(transcriber.initial_prompt),
                                      "id": r["id"], "row": r["row"],
                                      "split": r["split"], "emotion": r["emotion"], "ref": r["question"],
                                      "hyp": result.text, "asr_s": round(time.perf_counter() - t, 4),
                                      "audio_s": round(len(audio) / 16000, 3)}) + "\n")
                if k % 100 == 0:
                    out.flush()
                    print(f"  {asr}: {k}/{len(jobs)}", flush=True)


# ------------------------------------------------------------------ evaluation
def norm_words(s):
    s = s.lower().replace("’", "'")
    return re.sub(r"[^a-z0-9' ]+", " ", s).split()


def word_errors(ref, hyp):
    r, h = norm_words(ref), norm_words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def whisper_like(s):
    """The recogniser's habit on this dataset: '!' -> '.', and the first 'X. Why ...?' joined as 'X, why ...?'."""
    s = s.replace("!", ".")
    return re.sub(r"([.?]) ([A-Z])", lambda m: ", " + (m.group(2) if m.group(2) == "I" else m.group(2).lower()), s, count=1)


def strip_punct(s):
    return re.sub(r"[^\w\s']", "", s)


def load_models(names):
    predictors = {}
    for name in names:
        try:
            predictors[name] = load_predictor(SAVED_MODELS / name)
        except ModelNotAvailableError as e:
            print(f"skip {name}: {str(e)[:100]}", flush=True)
    return predictors


def evaluate(transcripts, predictors, split="test"):
    rows = [r for r in transcripts if r["split"] == split]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["asr"], r["cond"])].append(r)
    if not groups:
        return {}
    summary = {"split": split, "typed": {}, "punctuation_probe": {}, "transcripts": {}}
    ref = sorted(next(iter(groups.values())), key=lambda r: r["id"])
    ids, gold, typed = [r["id"] for r in ref], [r["emotion"] for r in ref], [r["ref"] for r in ref]
    acc = lambda pred: sum(a == b for a, b in zip(pred, gold)) / len(gold)  # noqa: E731
    punct = lambda texts: {"!": sum(t.count("!") for t in texts), ",": sum(t.count(",") for t in texts),  # noqa: E731
                           ".": sum(t.count(".") for t in texts)}
    typed_pred = {n: p.predict(typed) for n, p in predictors.items()}
    summary["typed"] = {"n": len(ids), "punctuation": punct(typed),
                        "accuracy": {n: round(acc(typed_pred[n]), 4) for n in predictors}}
    variants = {"typed, Whisper-like first sentence join": [whisper_like(t) for t in typed],
                "typed, punctuation stripped": [strip_punct(t) for t in typed]}
    summary["punctuation_probe"] = {v: {n: round(acc(p.predict(xs)), 4) for n, p in predictors.items()}
                                    for v, xs in variants.items()}
    for (asr, cond), rs in sorted(groups.items()):
        by_id = {r["id"]: r for r in rs}
        if set(by_id) != set(ids):
            continue  # incomplete (e.g. --rotate-conditions); reported separately below
        rs = [by_id[i] for i in ids]
        hyp = [r["hyp"] for r in rs]
        errs = [word_errors(r["ref"], r["hyp"]) for r in rs]
        entry = {"WER": round(sum(e for e, _ in errs) / sum(n for _, n in errs), 4),
                 "asr_mean_s": round(float(np.mean([r["asr_s"] for r in rs])), 3),
                 "audio_mean_s": round(float(np.mean([r["audio_s"] for r in rs])), 3),
                 "punctuation": punct(hyp),
                 "same_words_as_typed": sum(norm_words(r["ref"]) == norm_words(r["hyp"]) for r in rs),
                 "models": {}}
        for n, p in predictors.items():
            pred = p.predict(hyp)
            changed = [i for i in range(len(pred)) if pred[i] != typed_pred[n][i]]
            entry["models"][n] = {
                "accuracy": round(acc(pred), 4),
                "agreement_with_typed": round(1 - len(changed) / len(pred), 4),
                "flips": len(changed),
                "flips_with_identical_words": sum(norm_words(rs[i]["ref"]) == norm_words(rs[i]["hyp"]) for i in changed),
            }
            entry["models"][n]["accuracy_punct_stripped"] = round(acc(p.predict([strip_punct(h) for h in hyp])), 4)
        summary["transcripts"][f"{asr}/{cond}"] = entry
    return summary


def markdown(summary):
    names = list(summary["typed"]["accuracy"])
    head = "| Input | WER | ASR s / audio s | " + " | ".join(f"{n} acc (agree)" for n in names) + " | `!` |"
    lines = [head, "|" + "---|" * (4 + len(names))]
    lines.append("| typed | - | - | " + " | ".join(f"{summary['typed']['accuracy'][n]:.2%}" for n in names)
                 + f" | {summary['typed']['punctuation']['!']} |")
    for key, e in summary["transcripts"].items():
        cells = " | ".join(f"{e['models'][n]['accuracy']:.2%} ({e['models'][n]['agreement_with_typed']:.1%})" for n in names)
        lines.append(f"| {key} | {e['WER']:.2%} | {e['asr_mean_s']:.2f} / {e['audio_mean_s']:.2f} | {cells} | {e['punctuation']['!']} |")
    lines += ["", "Punctuation probe (typed questions, only punctuation changed):", ""]
    lines.append("| Variant | " + " | ".join(names) + " |")
    lines.append("|" + "---|" * (1 + len(names)))
    for v, accs in summary["punctuation_probe"].items():
        lines.append(f"| {v} | " + " | ".join(f"{accs[n]:.2%}" for n in names) + " |")
    lines += ["", "Flips (label on transcript differs from label on typed text) with identical words:", ""]
    for key, e in summary["transcripts"].items():
        lines.append(f"- {key}: " + ", ".join(f"{n} {m['flips_with_identical_words']}/{m['flips']}" for n, m in e["models"].items()))
    return "\n".join(lines) + "\n"


def write_asr_matrices(transcripts, predictors, asr):
    """confusion_matrix_asr.json per model: test-split transcripts of `asr`, every condition pooled."""
    rows = [r for r in transcripts if r["split"] == "test" and r["asr"] == asr]
    if not rows:
        raise SystemExit(f"No test-split transcripts for {asr}; run with --asr {asr} first.")
    conds = sorted({r["cond"] for r in rows})
    y_true = [constants.EMOTION_TO_ID[r["emotion"]] for r in rows]
    for name, p in predictors.items():
        y_pred = [constants.EMOTION_TO_ID[e] for e in p.predict([r["hyp"] for r in rows])]
        path = write_confusion_matrix(
            SAVED_MODELS / name, y_true, y_pred, constants.ID_TO_EMOTION, filename="confusion_matrix_asr.json",
            metadata={"measured_on": (f"faster-whisper {asr} (int8, beam 1, driving prompt={rows[0]['prompt']}) transcripts "
                                      f"of the 400 test questions spoken by macOS TTS in 6 accents; conditions "
                                      f"{', '.join(conds)} pooled"),
                      "made_by": "tools/asr_roundtrip.py --write-asr-matrix"})
        acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
        print(f"wrote {path.relative_to(EC_DIR)} (accuracy on transcripts {acc:.2%}, n={len(rows)})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True, help="audio and transcripts go here (keep it outside git)")
    ap.add_argument("--split", choices=["test", "train", "all"], default="test")
    ap.add_argument("--asr", nargs="+", default=["small.en"], help="faster-whisper sizes")
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    ap.add_argument("--rotate-conditions", action="store_true", help="one condition per question (for training data)")
    ap.add_argument("--no-prompt", action="store_true",
                    help="no driving-vocabulary initial prompt (as in the design doc); default: the Transcriber's 'auto'")
    ap.add_argument("--limit", type=int, help="only the first N questions of the split (quick checks)")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--no-eval", action="store_true", help="only produce transcripts")
    ap.add_argument("--write-asr-matrix", metavar="ASR", help="write confusion_matrix_asr.json from this recogniser's transcripts")
    ap.add_argument("--export", type=Path, help="copy all transcripts (text only) to this JSONL file")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    rows = [r for r in split_table() if args.split in ("all", r["split"])][: args.limit]
    transcripts_path = work / "transcripts.jsonl"

    if not args.write_asr_matrix or not transcripts_path.exists():
        tts(rows, work / "wav")
        transcribe(rows, work / "wav", transcripts_path, args.asr, args.conditions, args.rotate_conditions,
                   prompt=not args.no_prompt, threads=args.threads)
    transcripts = [json.loads(line) for line in open(transcripts_path, encoding="utf-8")]
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        keep = ["asr", "cond", "prompt", "id", "row", "split", "emotion", "hyp"]
        with open(args.export, "w", encoding="utf-8") as f:
            for r in transcripts:
                f.write(json.dumps({k: r[k] for k in keep}) + "\n")
        print(f"exported {len(transcripts)} transcripts to {args.export}")

    predictors = load_models(args.models) if not args.no_eval or args.write_asr_matrix else {}
    if args.write_asr_matrix:
        write_asr_matrices(transcripts, predictors, args.write_asr_matrix)
    if not args.no_eval and predictors:
        summary = evaluate(transcripts, predictors, "test")
        if summary:
            (work / "summary.json").write_text(json.dumps(summary, indent=1))
            (work / "summary.md").write_text(markdown(summary))
            print(markdown(summary))


if __name__ == "__main__":
    main()
