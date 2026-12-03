"""speech/open_corpora.py on synthetic scores: labels, the in-ride-style baseline, cutoffs, the measured
rows and writing them. No downloads, no speech models."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from hmm import HMM
from speech import cli, open_corpora as oc, prosody

SENSOR = Path(__file__).resolve().parent / "fixtures" / "prosody_arousal"  # frozen copy of the ASSUMED placeholder

LEVEL = {"neutral": 0.0, "calm": -0.06, "fearful": 0.30, "fear": 0.20, "anxious": 0.25, "happy": 0.28,
         "excited": 0.35, "encouraging": 0.15}


def test_clip_labels_for_each_corpus():
    assert oc.clip_labels("ravdess", "03-01-06-02-01-01-06.wav") == {
        "speaker": "ravdess-06", "emotion": "fearful", "sentence": "01", "intensity": "strong"}
    assert oc.clip_labels("ravdess", "03-01-05-01-01-01-06.wav") is None          # angry: not used
    assert oc.clip_labels("crema-d", "1001_DFA_NEU_XX.wav")["emotion"] == "neutral"
    assert oc.clip_labels("crema-d", "1008_IEO_FEA_HI.wav") == {
        "speaker": "crema-d-1008", "emotion": "fear", "sentence": "IEO", "intensity": "HI"}
    assert oc.clip_labels("jl", "female1_anxious_10a_1.wav") == {
        "speaker": "jl-female1", "emotion": "anxious", "sentence": "10a", "intensity": None}
    assert oc.clip_labels("jl", "male2_sad_1a_2.wav") is None


def synthetic_rows(seed=0):
    """Three corpora at different raw levels (as RAVDESS and CREMA-D differ), each speaker offset too."""
    rng = np.random.default_rng(seed)
    plan = {"ravdess": (0.43, ["neutral", "calm", "fearful", "happy"], ["01", "02"]),
            "crema-d": (0.32, ["neutral", "fear", "happy"], ["DFA", "IEO", "TSI", "WSI"]),
            "jl": (0.38, ["neutral", "anxious", "excited", "encouraging", "happy"], ["1a", "2a", "3b"])}
    rows = []
    for corpus, (level, emotions, sentences) in plan.items():
        n_speakers = 6 if corpus == "crema-d" else 3        # corpora differ in size
        for k in range(n_speakers):
            offset = rng.normal(0, 0.05)
            for emo in emotions:
                for sent in sentences:
                    for take in (1, 2):
                        a = level + offset + LEVEL[emo] + rng.normal(0, 0.03)
                        rows.append({"corpus": corpus, "file": f"{corpus}/{k}_{emo}_{sent}_{take}.wav",
                                     "speaker": f"{corpus}-{k}", "emotion": emo, "sentence": sent,
                                     "intensity": "normal" if corpus == "ravdess" else None, "arousal": float(a),
                                     "abstain": None, "abstain_without_fallback": None})
    return rows


def test_baseline_never_uses_the_clip_or_its_sentence():
    rows = oc.add_baselines(synthetic_rows(), baseline_turns=2)
    pool = {r["file"]: r for r in rows}
    for r in rows:
        assert r["z"] is not None
        # rebuild which neutral clips could have been used
        candidates = [x for x in rows if x["speaker"] == r["speaker"] and x["emotion"] == "neutral"
                      and x["file"] != r["file"] and x["sentence"] != r["sentence"]]
        means = {round(float(np.mean([a["arousal"], b["arousal"]])), 9)
                 for i, a in enumerate(candidates) for b in candidates[i + 1:]}
        assert round(r["baseline"], 9) in means
        assert pool[r["file"]]["z"] == pytest.approx(r["arousal"] - r["baseline"])
    again = oc.add_baselines(synthetic_rows(), baseline_turns=2)
    assert [r["z"] for r in again] == [r["z"] for r in rows]           # fixed seed: reproducible


def test_abstained_neutral_clips_are_not_baseline_material():
    rows = synthetic_rows()
    for r in rows:
        if r["speaker"] == "jl-0" and r["emotion"] == "neutral":
            r["abstain"] = "too noisy"
    oc.add_baselines(rows, baseline_turns=2)
    assert all(r["z"] is None for r in rows if r["speaker"] == "jl-0")


def test_tertiles_weight_each_corpus_equally():
    big = {"calm": {"a": [0.0] * 900, "b": [1.0] * 10}, "anxious": {"a": [2.0] * 900, "b": [3.0] * 10}}
    cut = oc.balanced_tertiles(big)
    # with equal corpus weight the pool is a quarter each of 0, 1, 2, 3: tertiles fall inside 1 and 2
    assert 0.0 < cut["low_below"] <= 1.0 and 2.0 <= cut["high_from"] < 3.0


def test_pseudo_counts_keep_the_shares_and_sum_to_100():
    for p in ([0.333, 0.333, 0.334], [0.005, 0.0, 0.995], [1 / 3, 1 / 3, 1 / 3]):
        counts = oc.pseudo_counts(p)
        assert sum(counts) == 100 and all(abs(c - 100 * x) < 1 for c, x in zip(counts, p))


def test_separation_pools_negatives_and_bootstraps_speakers():
    rows = oc.add_baselines(synthetic_rows(), baseline_turns=2)
    s = oc.separation(rows, "jl", "anxious", "excited+encouraging", "z", n_boot=200)
    assert s["n_neg"] == 2 * s["n_pos"] and s["speakers"] == 3
    assert s["ci95"][0] <= s["auc"] <= s["ci95"][1]
    assert oc.separation(rows, "ravdess", "fearful", "calm", "z", n_boot=50)["auc"] > 0.95
    assert oc.separation(rows, "ravdess", "fearful", "calm", "z", n_boot=50)["n_pos"] == 3 * 4


def test_raw_levels_differ_by_corpus_but_z_does_not():
    report = oc.analyse(synthetic_rows(), prosody.load_prosody_config(SENSOR), "audeering")
    means = report["mean_arousal"]
    assert means["ravdess"]["neutral"] - means["crema-d"]["neutral"] > 0.05
    lo = report["modes"]["baseline"]["leave_one_corpus_out"]
    for corpus in ("ravdess", "crema-d"):         # z cutoffs learnt on the other corpora still sort this one
        assert lo[corpus]["calm"][0] > lo[corpus]["calm"][2] and lo[corpus]["anxious"][2] > lo[corpus]["anxious"][0]


class FakeProsody:
    """Stands in for ProsodyEstimator in score(): analyze() and the abstain rule."""
    name = "audeering"

    def __init__(self):
        self.calls = 0

    def analyze(self, pcm):
        self.calls += 1
        sig = prosody.audio_mod.SignalQuality(2.0, 1.5, 20.0, 1.0, 0.1, 1.6)
        found_by = "loudness" if pcm == "scream" else "vad"
        return prosody.Measurement(0.7 if pcm == "scream" else 0.4, sig, prosody.VoiceFeatures(), found_by)

    def _abstain_reason(self, m, words=None):
        return None


def test_score_resumes_and_records_the_fallback(tmp_path):
    clips = [{"corpus": "ravdess", "file": "ravdess/a.wav", "path": "a"},
             {"corpus": "ravdess", "file": "ravdess/b.wav", "path": "b"}]
    fake = FakeProsody()
    load = {"a": "speech", "b": "scream"}.get
    out = tmp_path / "scores.jsonl"
    oc.score(clips[:1], "audeering", out, prosody=fake, load=load)
    oc.score(clips, "audeering", out, prosody=fake, load=load)
    assert fake.calls == 2                                           # a.wav was not scored twice
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["file"] for r in rows] == ["ravdess/a.wav", "ravdess/b.wav"]
    assert rows[1]["speech_found_by"] == "loudness" and rows[1]["abstain"] is None
    assert rows[1]["abstain_without_fallback"] == "no speech detected"
    loaded = oc.load_scores(clips, out, "audeering")
    assert loaded[1]["arousal"] == 0.7 and loaded[1]["path"] == "b"


def test_write_measures_calm_and_anxious_rows_and_keeps_the_others_assumed(tmp_path):
    shutil.copytree(SENSOR, tmp_path / "s")
    config = prosody.load_prosody_config(tmp_path / "s")
    reports = {b: oc.analyse(synthetic_rows(seed=i), config, b) for i, b in enumerate(oc.BACKENDS)}
    assert "| jl: anxious vs excited |" in oc.markdown(reports)
    oc.write(reports, tmp_path / "s")

    cfg = prosody.load_prosody_config(tmp_path / "s")
    assert cfg["baseline"] is True
    for b in oc.BACKENDS:
        assert cfg["baseline_mode"]["cutoffs"][b] == reports[b]["modes"]["baseline"]["cutoffs"]
        assert cfg["raw_mode"]["cutoffs"][b] == reports[b]["modes"]["raw"]["cutoffs"]
        assert cfg["baseline_mode"]["population_mean"][b] == reports[b]["population_mean"]
    assert cfg["baseline_mode"]["sensor_file"] == {"audeering": "confusion_matrix_baseline.json",
                                                   "odyssey": "confusion_matrix_baseline_odyssey.json"}
    assert cfg["raw_mode"]["sensor_file"]["odyssey"] == "confusion_matrix_odyssey.json"

    m = json.loads((tmp_path / "s" / "confusion_matrix_baseline_odyssey.json").read_text())
    assert m["status"] == "MEASURED_ACTED" and m["backend"] == "odyssey"
    assert m["row_status"] == {"anxious": "measured on acted corpora", "calm": "measured on acted corpora",
                               "curious": "ASSUMED", "confused": "ASSUMED"}
    assert m["counts"][2] == oc.ASSUMED_ROWS["curious"] and m["counts"][3] == oc.ASSUMED_ROWS["confused"]
    assert all(sum(row) == 100 for row in m["counts"])
    anxious, calm = m["p_pred_given_true"][0], m["p_pred_given_true"][1]
    assert anxious[2] > anxious[0] and calm[0] > calm[2]               # anxious reads high, calm reads low
    assert np.allclose(anxious, reports["odyssey"]["modes"]["baseline"]["p"]["anxious"], atol=0.01)

    fake = FakeProsody()
    fake.name = "odyssey"
    est = prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=fake)
    assert est.sensor_file.name == "confusion_matrix_baseline_odyssey.json" and est.sensor_matches_backend()
    h = HMM(channels={"audio": est.sensor_file})
    before = h.prior()["anxious"]
    assert h.update_multi({"audio": "high"})["anxious"] > before
    assert {p.name for p in SENSOR.iterdir()} == {"confusion_matrix.json", "confusion_matrix_baseline.json",
                                                  "predictor_config.json"}   # the fixture is untouched


@pytest.mark.parametrize("argv, expected", [([], None), (["--raw"], False), (["--baseline"], True)])
def test_cli_mode_flags(argv, expected):
    assert cli.build_parser().parse_args(["q.wav", *argv]).baseline is expected


def test_cli_raw_and_baseline_are_exclusive():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["q.wav", "--raw", "--baseline"])
