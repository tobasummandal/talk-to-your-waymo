"""Recording kit plan and session (fake microphone), and rebuilding the audio sensor matrices."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from speech import build_arousal_sensor as bas
from speech import prosody, record_kit

EC_DIR = Path(__file__).resolve().parents[1]
SENSOR = Path(__file__).resolve().parent / "fixtures" / "prosody_arousal"  # frozen copy of the ASSUMED placeholder


def test_plan_counts_and_labels():
    plan = record_kit.build_plan("justin", 0, per_state=40, incongruent=10)
    sets = [p["set"] for p in plan]
    assert sets.count("consent") == 1 and sets.count("baseline") == 5
    assert sets.count("congruent") == 160 and sets.count("incongruent") == 20
    for p in plan:
        if p["set"] == "congruent":
            assert p["target_state"] == p["word_label"]
        if p["set"] == "incongruent":
            assert {p["word_label"], p["target_state"]} == {"calm", "anxious"}
    assert "justin" in plan[0]["text"]
    assert len({p["clip_id"] for p in plan}) == len(plan)


def test_speakers_get_different_questions_test_split_first():
    plans = [record_kit.build_plan(f"s{i}", i) for i in range(3)]
    texts = [{p["text"] for p in plan if p["set"] in ("congruent", "incongruent")} for plan in plans]
    assert not (texts[0] & texts[1]) and not (texts[1] & texts[2]) and not (texts[0] & texts[2])
    first = [p for p in plans[0] if p["set"] == "congruent"]
    assert all(p["source_split"] == "test" for p in first)  # ~100 test questions per state cover speaker 0


def test_questions_carry_their_dataset_label():
    import pandas as pd

    df = pd.read_csv(record_kit.DATA_CSV)
    for p in record_kit.build_plan("x", 1, per_state=5, incongruent=2):
        if p["source_row"] is not None:
            assert df.loc[p["source_row"], "question"] == p["text"]
            assert df.loc[p["source_row"], "emotion"] == p["word_label"]


class FakeMic:
    def __init__(self):
        self.n = 0

    def record(self):
        self.n += 1
        return (0.1 * np.sin(np.arange(16000) / 5)).astype(np.float32)


def test_session_writes_manifest_and_resumes(tmp_path):
    plan = record_kit.build_plan("kate", 1, per_state=1, incongruent=1, n_baseline=1)
    answers = iter(["k", "r", "k", "k", "4", "s"])
    mic = FakeMic()
    record_kit.run_session("kate", plan[:4], tmp_path, "room", mic, ask=lambda _: next(answers), say=lambda *_: None)
    rows = [json.loads(line) for line in open(tmp_path / "kate" / "manifest.jsonl")]
    # consent kept; baseline: retake then kept; first congruent kept with rating 4; second skipped
    assert [r["clip_id"] for r in rows] == ["consent", "baseline_00", "calm_000"]
    assert rows[2]["self_rating"] == 4 and rows[2]["condition"] == "room" and rows[2]["target_state"] == "calm"
    assert (tmp_path / "kate" / "calm_000.wav").exists()
    # quit and resume: only the missing clips are asked for
    answers2 = iter(["q"])
    record_kit.run_session("kate", plan[:4], tmp_path, "room", mic, ask=lambda _: next(answers2), say=lambda *_: None)
    assert len(open(tmp_path / "kate" / "manifest.jsonl").readlines()) == 3


def test_auc():
    assert bas.auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert bas.auc([0.1], [0.9]) == 0.0
    assert bas.auc([0.5], [0.5]) == 0.5
    assert bas.auc([], [0.1]) is None


def fake_manifest(tmp_path):
    """Two speakers; anxious clips louder in arousal than calm ones; speaker b's voice sits 0.1 higher."""
    rows, arousal = [], {}
    levels = {"baseline": 0.30, "calm": 0.32, "curious": 0.45, "confused": 0.40, "anxious": 0.62}
    for spk, offset in (("a", 0.0), ("b", 0.1)):
        d = tmp_path / spk
        d.mkdir()
        items = [("baseline", "calm", f"baseline_{i}") for i in range(3)]
        items += [("congruent", s, f"{s}_{i}") for s in ["calm", "curious", "anxious", "confused"] for i in range(6)]
        items += [("incongruent", "anxious", f"inc_{i}") for i in range(2)]
        with open(d / "manifest.jsonl", "w") as f:
            f.write(json.dumps({"clip_id": "consent", "set": "consent", "speaker": spk, "file": "consent.wav"}) + "\n")
            for k, (set_, state, cid) in enumerate(items):
                level = levels["baseline" if set_ == "baseline" else state] + offset + 0.01 * (k % 3)
                arousal[f"{spk}/{cid}.wav"] = level
                f.write(json.dumps({"clip_id": cid, "set": set_, "target_state": state, "speaker": spk,
                                    "file": f"{cid}.wav"}) + "\n")
    return [tmp_path / "a" / "manifest.jsonl", tmp_path / "b" / "manifest.jsonl"], arousal


def test_build_sensor_end_to_end(tmp_path, monkeypatch):
    manifests, arousal = fake_manifest(tmp_path)
    shutil.copytree(SENSOR, tmp_path / "sensor")
    source = {p.name: p.read_bytes() for p in SENSOR.iterdir()}

    class Fake:
        name = "audeering"

    def fake_estimator(sensor_dir, backend=None):
        return prosody.ProsodyEstimator(sensor_dir=sensor_dir, backend=Fake())

    def fake_analyze(self, path):
        sig = prosody.audio_mod.SignalQuality(2.0, 1.5, 30.0, 1.0, 0.1, 1.6)
        return prosody.Measurement(arousal[path], sig, prosody.VoiceFeatures())

    monkeypatch.setattr(bas, "ProsodyEstimator", fake_estimator)
    monkeypatch.setattr(prosody.ProsodyEstimator, "analyze", fake_analyze)
    monkeypatch.setattr(bas, "load_audio", lambda p: f"{Path(p).parent.name}/{Path(p).name}")

    report = bas.main([str(m) for m in manifests] + ["--sensor-dir", str(tmp_path / "sensor"), "--refit-cutoffs",
                                                     "--report", str(tmp_path / "report.json")])
    assert report["auc_anxious_vs_calm"]["raw"]["all"] == 1.0
    assert report["auc_anxious_vs_calm"]["baseline_z"]["a"] == 1.0
    raw = json.loads((tmp_path / "sensor" / "confusion_matrix.json").read_text())
    assert raw["status"] == "MEASURED" and raw["observations"] == ["low", "mid", "high"]
    assert raw["speakers"] == ["a", "b"] and raw["n_test"] == 2 * 26
    # anxious clips are the most aroused, so they land in "high"
    assert raw["counts"][0][2] == 16
    base = json.loads((tmp_path / "sensor" / "confusion_matrix_baseline.json").read_text())
    assert base["binning"] == "baseline mode"
    cfg = json.loads((tmp_path / "sensor" / "predictor_config.json").read_text())
    assert cfg["raw_mode"]["cutoffs"]["audeering"] == raw["cutoffs"]
    # the folder it was copied from is untouched
    assert {p.name: p.read_bytes() for p in SENSOR.iterdir()} == source
    # and the HMM can use the measured matrix
    from hmm import HMM

    h = HMM(channels={"audio": tmp_path / "sensor" / "confusion_matrix.json"})
    h.update_multi({"audio": "high"})
    assert h.most_likely_emotion() == "anxious"


def test_dry_run_writes_nothing(tmp_path, monkeypatch):
    manifests, arousal = fake_manifest(tmp_path)
    shutil.copytree(SENSOR, tmp_path / "sensor")
    before = {p.name: p.read_bytes() for p in (tmp_path / "sensor").iterdir()}

    class Fake:
        name = "audeering"

    monkeypatch.setattr(bas, "ProsodyEstimator", lambda sensor_dir, backend=None: prosody.ProsodyEstimator(sensor_dir=sensor_dir, backend=Fake()))
    monkeypatch.setattr(prosody.ProsodyEstimator, "analyze", lambda self, p: prosody.Measurement(
        arousal[p], prosody.audio_mod.SignalQuality(2.0, 1.5, 30.0, 1.0, 0.1, 1.6), prosody.VoiceFeatures()))
    monkeypatch.setattr(bas, "load_audio", lambda p: f"{Path(p).parent.name}/{Path(p).name}")
    bas.main([str(m) for m in manifests] + ["--sensor-dir", str(tmp_path / "sensor"), "--dry-run"])
    assert {p.name: p.read_bytes() for p in (tmp_path / "sensor").iterdir()} == before
