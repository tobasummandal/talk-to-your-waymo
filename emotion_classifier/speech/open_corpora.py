"""Measure the voice channel's settings on open acted corpora (no team recordings needed).

A real rider has no voice sample on file, so the voice channel compares each rider with their own
first questions (baseline mode, the default). This tool measures what that mode needs, for each
arousal backend, on three openly licensed acted corpora:

  - baseline-mode cutoffs on z = arousal - the speaker's baseline (and raw-mode cutoffs, reported
    and refitted, though raw scores do not transfer between recording setups);
  - the calm and anxious rows of the voice sensor model, P(low / mid / high | state), for both
    modes. The curious and confused rows stay ASSUMED: no open corpus has a good source for them;
  - the population mean used for a rider's first question, before they have a baseline;
  - how well arousal separates the states (AUC, raw and speaker-normalised), and how often the
    channel abstains per acted emotion, with and without the loudness fallback.

Corpora and their mapping to the project's states:

  corpus     licence          download                           calm row              anxious row   baseline material
  RAVDESS    CC BY-NC-SA 4.0  Zenodo record 1188976 (208 MB)     calm + neutral        fearful       neutral
  CREMA-D    ODbL 1.0         GitHub CheyneyComputerScience      neutral               fear          neutral
  JL-Corpus  CC0 1.0          Kaggle tli725/jl-corpus (1.3 GB)   (none)                anxious       neutral

Other emotions are scored for the separation report only: RAVDESS happy; CREMA-D happy; JL excited,
encouraging and happy. Everything is acted studio speech, so every number is an upper bound for a
real passenger in a car.

A clip is scored with the app's own audio path: ProsodyEstimator.analyze (Silero VAD with the
loudness fallback, trim, arousal) and the channel's abstain rule, but without the speech recogniser.
So the abstention counts leave out one live check: in the app a clip found only by loudness is also
skipped if no words are recognised in it (transcribing it again without Whisper's VAD when the first
pass heard nothing). A speaker's baseline imitates
the in-ride one: the mean of `baseline_turns` (2) of that speaker's usable neutral clips, drawn
with a fixed seed, never the clip itself or another take of the same sentence. Cutoffs are the
tertiles of the calm and anxious clips pooled with equal weight per state and, within a state, per
corpus, so no corpus dominates because it is bigger. The rows are the per-corpus bin shares
averaged the same way, stored as pseudo-counts out of 100 like the hand-set rows (the HMM adds 1 to
every count, so no cell drops below about 1%).

Run from emotion_classifier/ (needs requirements-speech.txt; downloads ~1.5 GB once into the
git-ignored cache, never into git; models run on the CPU, 10-16 min per backend):

    python -m speech.open_corpora                         # download, score with both backends, report
    python -m speech.open_corpora --write                 # ... and update saved_models/prosody_arousal/
    python -m speech.open_corpora --backends audeering --cache /tmp/corpora
    python -m speech.open_corpora --report-only --write   # reuse cached scores

Corpus citations: Livingstone & Russo 2018 (RAVDESS, PLoS ONE); Cao et al. 2014 (CREMA-D, IEEE
Trans. Affective Computing); James, Tian & Watson 2018 (JL-Corpus, Interspeech).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "speech"

import constants  # noqa: E402

from .prosody import DEFAULT_SENSOR_DIR, OBSERVATIONS, arousal_bin, load_prosody_config, mode_sensor_file  # noqa: E402

EC_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = EC_DIR / "corpora"           # git-ignored
BACKENDS = ("audeering", "odyssey")
MODES = (("baseline", "z", "baseline_mode"), ("raw", "arousal", "raw_mode"))
SEED = 0

RAVDESS_URL = "https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content"
RAVDESS_MD5 = "bc696df654c87fed845eb13823edef8a"
CREMAD_TREE = "https://api.github.com/repos/CheyneyComputerScience/CREMA-D/git/trees/{}"
CREMAD_FILE = "https://github.com/CheyneyComputerScience/CREMA-D/raw/master/AudioWAV/{}"
JL_URL = "https://www.kaggle.com/api/v1/datasets/download/tli725/jl-corpus"   # public; no sign-in needed
JL_DIR = "Raw JL corpus (unchecked and unannotated)/JL(wav+txt)/"

CORPORA = {
    "ravdess": {"name": "RAVDESS", "licence": "CC BY-NC-SA 4.0", "url": "https://zenodo.org/records/1188976"},
    "crema-d": {"name": "CREMA-D", "licence": "ODbL 1.0", "url": "https://github.com/CheyneyComputerScience/CREMA-D"},
    "jl": {"name": "JL-Corpus", "licence": "CC0 1.0", "url": "https://www.kaggle.com/datasets/tli725/jl-corpus"},
}
# corpus emotion -> project state for the sensor rows (None: separation report only)
STATE_OF = {
    "ravdess": {"calm": "calm", "neutral": "calm", "fearful": "anxious", "happy": None},
    "crema-d": {"neutral": "calm", "fear": "anxious", "happy": None},
    "jl": {"anxious": "anxious", "neutral": None, "excited": None, "encouraging": None, "happy": None},
}
BASELINE_EMOTION = {"ravdess": "neutral", "crema-d": "neutral", "jl": "neutral"}
# (corpus, positive, negative) pairs for the separation report
COMPARISONS = [
    ("ravdess", "fearful", "calm"), ("ravdess", "fearful", "neutral"), ("ravdess", "fearful", "happy"),
    ("crema-d", "fear", "neutral"), ("crema-d", "fear", "happy"),
    ("jl", "anxious", "excited"), ("jl", "anxious", "encouraging"), ("jl", "anxious", "excited+encouraging"),
    ("jl", "anxious", "happy"), ("jl", "anxious", "neutral"),
]
# hand-set rows from the design doc (pseudo-counts out of 100); no open corpus measures these
ASSUMED_ROWS = {"curious": [25, 45, 30], "confused": [30, 45, 25]}

RAVDESS_EMOTIONS = {"01": "neutral", "02": "calm", "03": "happy", "06": "fearful"}
CREMAD_EMOTIONS = {"NEU": "neutral", "FEA": "fear", "HAP": "happy"}
JL_EMOTIONS = {"anxious", "neutral", "excited", "encouraging", "happy"}


# ------------------------------------------------------------------------------------ download
def _fetch(url, dest, headers=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "talk-to-your-waymo-corpus-tool", **(headers or {})})
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.replace(dest)
    return dest


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_ravdess(cache):
    root = cache / "ravdess"
    zpath = root / "Audio_Speech_Actors_01-24.zip"
    if not zpath.exists():
        print("RAVDESS: downloading 208 MB from Zenodo ...", flush=True)
        _fetch(RAVDESS_URL, zpath)
    if _md5(zpath) != RAVDESS_MD5:
        raise SystemExit(f"RAVDESS: checksum mismatch for {zpath}; delete it and run again.")
    out = root / "wav"
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.endswith(".wav") and name.split("/")[-1].split("-")[2] in RAVDESS_EMOTIONS:
                target = out / name.split("/")[-1]
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(name))
    return out


def download_cremad(cache, workers=8):
    out = cache / "crema-d" / "wav"
    listing = cache / "crema-d" / "files.txt"
    if not listing.exists():
        def tree(sha):
            req = urllib.request.Request(CREMAD_TREE.format(sha), headers={"User-Agent": "corpus-tool"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["tree"]

        audio_sha = next(t["sha"] for t in tree("master") if t["path"] == "AudioWAV")
        names = sorted(t["path"] for t in tree(audio_sha)
                       if t["path"].endswith(".wav") and t["path"].split("_")[2] in CREMAD_EMOTIONS)
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text("\n".join(names) + "\n")
    names = listing.read_text().split()
    todo = [n for n in names if not (out / n).exists()]
    if todo:
        print(f"CREMA-D: downloading {len(todo)} of {len(names)} clips from GitHub ...", flush=True)

        def get(name):
            try:
                _fetch(CREMAD_FILE.format(name), out / name)
                return None
            except Exception as e:  # a few clips are missing upstream (e.g. actor 1008's WSI)
                return f"{name}: {e}"

        with ThreadPoolExecutor(workers) as pool:
            failed = [f for f in pool.map(get, todo) if f]
        if failed:
            print(f"CREMA-D: {len(failed)} clips could not be downloaded (left out): {failed[:3]} ...", flush=True)
    return out


def download_jl(cache):
    root = cache / "jl"
    zpath = root / "archive.zip"
    if not zpath.exists():
        print("JL-Corpus: downloading 1.3 GB from Kaggle (public, no sign-in) ...", flush=True)
        _fetch(JL_URL, zpath)
    out = root / "wav"
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            base = name.split("/")[-1]
            if name.startswith(JL_DIR) and base.endswith(".wav") and base.split("_")[1] in JL_EMOTIONS:
                target = out / base
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(name))
    return out


DOWNLOADERS = {"ravdess": download_ravdess, "crema-d": download_cremad, "jl": download_jl}


# ------------------------------------------------------------------------------------ labels
def clip_labels(corpus, path):
    """{speaker, emotion, sentence, intensity} from a corpus file name, or None to skip the file."""
    stem = Path(path).stem
    if corpus == "ravdess":   # modality-channel-emotion-intensity-statement-repetition-actor
        _, _, emo, intensity, statement, _, actor = stem.split("-")
        if emo not in RAVDESS_EMOTIONS:
            return None
        return {"speaker": f"ravdess-{actor}", "emotion": RAVDESS_EMOTIONS[emo], "sentence": statement,
                "intensity": "strong" if intensity == "02" else "normal"}
    if corpus == "crema-d":   # actor_sentence_emotion_level
        actor, sentence, emo, level = stem.split("_")
        if emo not in CREMAD_EMOTIONS:
            return None
        return {"speaker": f"crema-d-{actor}", "emotion": CREMAD_EMOTIONS[emo], "sentence": sentence,
                "intensity": level}
    if corpus == "jl":        # speaker_emotion_sentence_take, e.g. female1_anxious_10a_1
        speaker, emo, sentence, _ = stem.split("_")
        if emo not in JL_EMOTIONS:
            return None
        return {"speaker": f"jl-{speaker}", "emotion": emo, "sentence": sentence, "intensity": None}
    raise ValueError(corpus)


def list_clips(cache, corpora):
    clips = []
    for corpus in corpora:
        folder = {"ravdess": cache / "ravdess" / "wav", "crema-d": cache / "crema-d" / "wav",
                  "jl": cache / "jl" / "wav"}[corpus]
        for path in sorted(folder.glob("*.wav")):
            labels = clip_labels(corpus, path)
            if labels:
                clips.append({"corpus": corpus, "file": f"{corpus}/{path.name}", "path": str(path), **labels})
    return clips


# ------------------------------------------------------------------------------------ scoring
def score(clips, backend, scores_path, prosody=None, load=None):
    """Score every clip with one backend through the app's own analyze() and abstain rule (without the
    live word check: no speech recogniser runs here). Appends
    to scores_path (JSONL) and skips clips already there, so an interrupted run resumes."""
    from .audio import load_audio

    load = load or load_audio
    done = set()
    if scores_path.exists():
        for line in open(scores_path, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["backend"], r["file"]))
    todo = [c for c in clips if (backend, c["file"]) not in done]
    if not todo:
        return
    if prosody is None:
        from .prosody import ProsodyEstimator

        prosody = ProsodyEstimator(backend=backend, cpu_threads=6)
    print(f"{backend}: scoring {len(todo)} clips ...", flush=True)
    t0 = time.perf_counter()
    with open(scores_path, "a", encoding="utf-8") as f:
        for i, c in enumerate(todo, 1):
            m = prosody.analyze(load(c["path"]))
            reason = prosody._abstain_reason(m)
            # what the channel did before the loudness fallback: no VAD speech = no reading
            old_reason = "no speech detected" if m.speech_found_by == "loudness" else reason
            f.write(json.dumps({
                "backend": backend, "file": c["file"], "arousal": m.arousal,
                "voiced_s": round(m.signal.voiced_s, 3),
                "snr_db": None if m.signal.snr_db is None else round(m.signal.snr_db, 2),
                "speech_found_by": m.speech_found_by, "abstain": reason, "abstain_without_fallback": old_reason,
            }) + "\n")
            if i % 250 == 0:
                f.flush()
                print(f"  {i}/{len(todo)}  ({(time.perf_counter() - t0) / i:.2f} s/clip)", flush=True)


def load_scores(clips, scores_path, backend):
    by_file = {}
    for line in open(scores_path, encoding="utf-8"):
        r = json.loads(line)
        if r["backend"] == backend:
            by_file[r["file"]] = r
    return [{**c, **by_file[c["file"]]} for c in clips if c["file"] in by_file]


# ------------------------------------------------------------------------------------ analysis
def add_baselines(rows, baseline_turns, seed=SEED):
    """z = arousal - mean of `baseline_turns` usable neutral clips of the same speaker, drawn with a
    fixed seed per clip, never the clip itself or another take of its sentence."""
    pool = defaultdict(list)
    for r in rows:
        if r["emotion"] == BASELINE_EMOTION[r["corpus"]] and not r["abstain"]:
            pool[r["speaker"]].append(r)
    for r in rows:
        r["z"] = r["baseline"] = None
        if r["arousal"] is None:
            continue
        candidates = [b for b in pool[r["speaker"]] if b["file"] != r["file"] and b["sentence"] != r["sentence"]]
        if not candidates:
            continue
        rng = random.Random(f"{seed}:{r['file']}")
        picked = rng.sample(candidates, min(baseline_turns, len(candidates)))
        r["baseline"] = float(np.mean([b["arousal"] for b in picked]))
        r["z"] = r["arousal"] - r["baseline"]
    return rows


def auc(pos, neg):
    """P(a random positive scores higher than a random negative), ties count half."""
    if not len(pos) or not len(neg):
        return None
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def _matches(row, emotion):
    return row["emotion"] in emotion.split("+")


def separation(rows, corpus, pos, neg, key, n_boot=1000, seed=SEED):
    """Pooled AUC of pos vs neg on usable clips, with a 95% bootstrap interval over speakers."""
    use = [r for r in rows if r["corpus"] == corpus and not r["abstain"] and r.get(key) is not None]
    by_spk = defaultdict(lambda: ([], []))
    for r in use:
        if _matches(r, pos):
            by_spk[r["speaker"]][0].append(r[key])
        elif _matches(r, neg):
            by_spk[r["speaker"]][1].append(r[key])
    speakers = sorted(by_spk)
    p = [v for s in speakers for v in by_spk[s][0]]
    n = [v for s in speakers for v in by_spk[s][1]]
    value = auc(p, n)
    if value is None:
        return None
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(len(speakers), len(speakers))
        bp = [v for i in pick for v in by_spk[speakers[i]][0]]
        bn = [v for i in pick for v in by_spk[speakers[i]][1]]
        if bp and bn:
            boot.append(auc(bp, bn))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"auc": round(value, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)],
            "n_pos": len(p), "n_neg": len(n), "speakers": len(speakers)}


def state_rows(rows, key):
    """{state: {corpus: [values]}} for the sensor rows (usable clips only)."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        state = STATE_OF[r["corpus"]].get(r["emotion"])
        if state and not r["abstain"] and r.get(key) is not None:
            out[state][r["corpus"]].append(r[key])
    return out


def weighted_quantiles(values, weights, qs):
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    cum = (np.cumsum(w) - 0.5 * w) / w.sum()
    return [float(np.interp(q, cum, v)) for q in qs]


def balanced_tertiles(groups):
    """Cutoffs at the tertiles of the calm and anxious values pooled with equal weight per state
    and, within a state, per corpus. groups: {state: {corpus: [values]}}."""
    values, weights = [], []
    states = [s for s in ("calm", "anxious") if groups.get(s)]
    for s in states:
        for corpus, vals in groups[s].items():
            values += vals
            weights += [1 / (len(states) * len(groups[s]) * len(vals))] * len(vals)
    lo, hi = weighted_quantiles(values, weights, [1 / 3, 2 / 3])
    return {"low_below": round(lo, 3), "high_from": round(hi, 3)}


def bin_shares(values, cutoffs):
    bins = [arousal_bin(v, cutoffs) for v in values]
    return [bins.count(o) / len(bins) for o in OBSERVATIONS]


def balanced_row(by_corpus, cutoffs):
    """The per-corpus bin shares averaged with equal weight per corpus."""
    return list(np.mean([bin_shares(v, cutoffs) for v in by_corpus.values()], axis=0))


def pseudo_counts(p, total=100):
    """Integer counts out of `total` with the same shares (largest remainder)."""
    raw = np.asarray(p) * total
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: total - counts.sum()]:
        counts[i] += 1
    return counts.tolist()


def leave_one_corpus_out(groups):
    """Fit cutoffs without one corpus, bin that corpus with them: does the setting transfer?"""
    out = {}
    corpora = sorted({c for s in groups.values() for c in s})
    for held in corpora:
        train = {s: {c: v for c, v in g.items() if c != held} for s, g in groups.items()}
        train = {s: g for s, g in train.items() if g}
        if not train.get("calm") or not train.get("anxious"):
            continue
        cut = balanced_tertiles(train)
        out[held] = {"cutoffs": cut}
        for s in ("calm", "anxious"):
            if held in groups.get(s, {}):
                out[held][s] = [round(x, 3) for x in bin_shares(groups[s][held], cut)]
    return out


def abstention(rows):
    """{corpus: {emotion[/intensity]: [n, abstained now, abstained without the loudness fallback]}}."""
    out = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for r in rows:
        key = r["emotion"] + (f" ({r['intensity']})" if r["corpus"] == "ravdess" and r["emotion"] != "neutral" else "")
        cell = out[r["corpus"]][key]
        cell[0] += 1
        cell[1] += bool(r["abstain"])
        cell[2] += bool(r["abstain_without_fallback"])
    return {c: dict(v) for c, v in out.items()}


def analyse(rows, config, backend):
    bm = config["baseline_mode"]
    add_baselines(rows, bm["baseline_turns"])
    report = {"backend": backend, "clips": len(rows),
              "speakers": {c: len({r["speaker"] for r in rows if r["corpus"] == c}) for c in CORPORA},
              "separation": {}, "modes": {}, "abstention": abstention(rows), "mean_arousal": {}}
    for corpus, pos, neg in COMPARISONS:
        name = f"{corpus}: {pos} vs {neg}"
        report["separation"][name] = {k: separation(rows, corpus, pos, neg, k) for k in ("arousal", "z")}
    for corpus in CORPORA:
        emos = sorted({r["emotion"] for r in rows if r["corpus"] == corpus})
        report["mean_arousal"][corpus] = {
            e: round(float(np.mean([r["arousal"] for r in rows if r["corpus"] == corpus and r["emotion"] == e
                                    and not r["abstain"]])), 3) for e in emos}
    neutral = [report["mean_arousal"][c].get(BASELINE_EMOTION[c]) for c in CORPORA]
    report["population_mean"] = round(float(np.mean([v for v in neutral if v is not None])), 3)
    for mode, key, section in MODES:
        groups = state_rows(rows, key)
        cut = balanced_tertiles(groups)
        rows_p = {s: balanced_row(groups[s], cut) for s in ("calm", "anxious")}
        report["modes"][mode] = {
            "cutoffs": cut,
            "p": {s: [round(x, 3) for x in v] for s, v in rows_p.items()},
            "per_corpus": {s: {c: [round(x, 3) for x in bin_shares(v, cut)] for c, v in groups[s].items()}
                           for s in ("calm", "anxious")},
            "clips": {s: {c: len(v) for c, v in groups[s].items()} for s in ("calm", "anxious")},
            "shipped_cutoffs": config[section]["cutoffs"].get(backend),
            "with_shipped_cutoffs": {s: {c: [round(x, 3) for x in bin_shares(v, config[section]["cutoffs"][backend])]
                                         for c, v in groups[s].items()} for s in ("calm", "anxious")},
            "leave_one_corpus_out": leave_one_corpus_out(groups),
        }
    return report


# ------------------------------------------------------------------------------------ writing
def matrix_json(report, mode, backend, when):
    m = report["modes"][mode]
    counts, p = [], []
    for i in sorted(constants.ID_TO_EMOTION):
        state = constants.ID_TO_EMOTION[i]
        row = pseudo_counts(m["p"][state]) if state in m["p"] else list(ASSUMED_ROWS[state])
        counts.append(row)
        p.append([c / sum(row) for c in row])
    corpora = ", ".join(f"{CORPORA[c]['name']} ({CORPORA[c]['licence']})" for c in CORPORA)
    return {
        "status": "MEASURED_ACTED",
        "warning": ("Calm and anxious rows MEASURED ON ACTED STUDIO SPEECH (RAVDESS, CREMA-D, JL-Corpus): an upper "
                    "bound for real riders. Curious and confused rows are still ASSUMED (hand-set in the design doc; "
                    "no open corpus has them). Stored as pseudo-counts out of 100 per row."),
        "row_status": {s: ("measured on acted corpora" if s in m["p"] else "ASSUMED")
                       for s in constants.EMOTION_TO_ID},
        "emotions": [constants.ID_TO_EMOTION[i] for i in sorted(constants.ID_TO_EMOTION)],
        "rows": "true emotion",
        "columns": "observation",
        "observations": list(OBSERVATIONS),
        "binning": ("z = arousal - passenger baseline, baseline_mode cutoffs" if mode == "baseline"
                    else "raw arousal score, raw_mode cutoffs"),
        "backend": backend,
        "cutoffs": m["cutoffs"],
        "n_test": int(sum(map(sum, counts))),
        "counts": counts,
        "p_pred_given_true": p,
        "measured_clips": m["clips"],
        "corpora": corpora,
        "mapping": "calm: RAVDESS calm + neutral, CREMA-D neutral; anxious: RAVDESS fearful, CREMA-D fear, JL anxious",
        "measured": when,
        "made_by": "speech/open_corpora.py --write",
    }


def write(reports, sensor_dir):
    """Update predictor_config.json (cutoffs, population mean, per-backend sensor files) and write
    one sensor matrix per mode and backend."""
    sensor_dir = Path(sensor_dir)
    config = load_prosody_config(sensor_dir)
    when = datetime.now(timezone.utc).date().isoformat()
    for backend, report in reports.items():
        for mode, _, section in MODES:
            sec = config[section]
            sec["cutoffs"][backend] = report["modes"][mode]["cutoffs"]
            names = sec["sensor_file"] if isinstance(sec["sensor_file"], dict) else {config["backend"]: sec["sensor_file"]}
            if backend not in names:
                stem = Path(names[config["backend"]]).stem
                names[backend] = f"{stem}_{backend}.json"
            sec["sensor_file"] = names
            fname = mode_sensor_file(sec, backend, config["backend"])
            with open(sensor_dir / fname, "w", encoding="utf-8") as f:
                json.dump(matrix_json(report, mode, backend, when), f, indent=2)
            print(f"wrote {sensor_dir / fname}")
        pm = config["baseline_mode"]["population_mean"]
        if not isinstance(pm, dict):
            pm = {config["backend"]: pm}
        pm[backend] = report["population_mean"]
        config["baseline_mode"]["population_mean"] = pm
    source = (f"Measured {when} with speech/open_corpora.py on acted studio speech (RAVDESS, CREMA-D, JL-Corpus): "
              "tertiles of the calm and anxious clips, equal weight per state and per corpus. An upper bound; "
              "acted corpora are not a car microphone.")
    config["baseline_mode"]["cutoffs_source"] = source + " z uses each speaker's own baseline (2 neutral clips)."
    first, levels = next(iter(reports.items()))
    neutral = ", ".join(f"{CORPORA[c]['name']} {m[BASELINE_EMOTION[c]]:.2f}"
                        for c, m in levels["mean_arousal"].items() if BASELINE_EMOTION[c] in m)
    config["raw_mode"]["cutoffs_source"] = source + (f" Raw levels shift between recording setups (neutral speech "
                                                     f"with {first}: {neutral}), so these transfer poorly; baseline "
                                                     "mode is the default.")
    config["baseline_mode"]["population_mean_source"] = ("Mean arousal of neutral speech, averaged over RAVDESS, "
                                                         "CREMA-D and JL-Corpus with equal weight (speech/open_corpora.py).")
    with open(sensor_dir / "predictor_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    print(f"updated {sensor_dir / 'predictor_config.json'}")


# ------------------------------------------------------------------------------------ printing
def _fmt_sep(s):
    return "-" if s is None else f"{s['auc']:.2f} [{s['ci95'][0]:.2f}-{s['ci95'][1]:.2f}]"


def markdown(reports):
    """The README tables."""
    lines = []
    backends = list(reports)
    head = " | ".join(f"{b} raw | {b} z" for b in backends)
    lines += [f"| Corpus: comparison | {head} |", "|---|" + "---|" * (2 * len(backends))]
    for name in reports[backends[0]]["separation"]:
        cells = " | ".join(f"{_fmt_sep(reports[b]['separation'][name]['arousal'])} | "
                           f"{_fmt_sep(reports[b]['separation'][name]['z'])}" for b in backends)
        lines.append(f"| {name} | {cells} |")
    for b in backends:
        r = reports[b]
        lines += ["", f"**{b}**: population mean {r['population_mean']}; mean raw arousal by corpus: "
                  + "; ".join(f"{CORPORA[c]['name']} " + ", ".join(f"{e} {v}" for e, v in m.items())
                              for c, m in r["mean_arousal"].items())]
        for mode in ("baseline", "raw"):
            m = r["modes"][mode]
            lines += ["", f"| {b}, {mode} mode, cutoffs {m['cutoffs']['low_below']} / {m['cutoffs']['high_from']} "
                      "| low | mid | high |", "|---|---|---|---|"]
            for s in ("calm", "anxious"):
                lines.append(f"| **{s}** (balanced) | " + " | ".join(f"{x:.2f}" for x in m["p"][s]) + " |")
                for c, v in m["per_corpus"][s].items():
                    lines.append(f"| &nbsp; {CORPORA[c]['name']} ({m['clips'][s][c]} clips) | "
                                 + " | ".join(f"{x:.2f}" for x in v) + " |")
            lines += ["", f"Leave one corpus out ({mode}): " + "; ".join(
                f"{CORPORA[c]['name']} binned with cutoffs {v['cutoffs']['low_below']}/{v['cutoffs']['high_from']} "
                "from the others: " + ", ".join(f"{s} low/mid/high {'/'.join(f'{x:.2f}' for x in v[s])}"
                                              for s in ("calm", "anxious") if s in v)
                for c, v in m["leave_one_corpus_out"].items())]
    b = backends[0]
    lines += ["", "Abstention without the live word check (no speech recogniser runs here; the app also skips a",
              "clip found only by loudness if no words are recognised in it, even transcribed without Whisper's VAD).",
              "", "| Abstained (now / before the loudness fallback) | clips | now | before |", "|---|---|---|---|"]
    for c, emos in reports[b]["abstention"].items():
        for e, (n, now, before) in sorted(emos.items()):
            lines.append(f"| {CORPORA[c]['name']} {e} | {n} | {now} ({now / n:.0%}) | {before} ({before / n:.0%}) |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="download and score cache (default %(default)s)")
    ap.add_argument("--backends", default=",".join(BACKENDS), help="comma-separated (default %(default)s)")
    ap.add_argument("--corpora", default=",".join(CORPORA), help="comma-separated (default %(default)s)")
    ap.add_argument("--sensor-dir", type=Path, default=DEFAULT_SENSOR_DIR)
    ap.add_argument("--report-only", action="store_true", help="no downloads or scoring; use the cached scores")
    ap.add_argument("--write", action="store_true", help="update the cutoffs and sensor matrices in --sensor-dir")
    args = ap.parse_args(argv)

    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    corpora = args.corpora.split(",")
    backends = args.backends.split(",")
    if not args.report_only:
        for c in corpora:
            DOWNLOADERS[c](cache)
    clips = list_clips(cache, corpora)
    print(f"{len(clips)} clips: " + ", ".join(f"{c} {sum(x['corpus'] == c for x in clips)}" for c in corpora))
    scores_path = cache / "scores.jsonl"
    config = load_prosody_config(args.sensor_dir)
    reports = {}
    for b in backends:
        if not args.report_only:
            score(clips, b, scores_path)
        reports[b] = analyse(load_scores(clips, scores_path, b), config, b)
    (cache / "report.json").write_text(json.dumps(reports, indent=1))
    print("\n" + markdown(reports))
    print(f"\nfull report: {cache / 'report.json'}")
    if args.write:
        write(reports, args.sensor_dir)
    return reports


if __name__ == "__main__":
    main()
