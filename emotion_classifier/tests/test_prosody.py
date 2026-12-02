"""ProsodyEstimator with a fake arousal model: default raw-score mode and the optional baseline mode."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from speech import prosody
from speech.audio import SAMPLE_RATE, signal_quality

EC_DIR = Path(__file__).resolve().parents[1]
SENSOR = Path(__file__).resolve().parent / "fixtures" / "prosody_arousal"  # frozen copy of the ASSUMED placeholder


class FakeArousal:
    name = "audeering"

    def __init__(self, values):
        self.values = list(values)

    def arousal(self, pcm16k):
        return self.values.pop(0)


def voice(seconds=2.0, f0=150.0, amp=0.3, noise=0.0, silence=0.3, seed=0):
    """A buzzy harmonic 'voice' with amplitude modulation (VAD-friendly) between silences."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
    x *= 0.6 + 0.4 * np.sin(2 * np.pi * 4 * t) ** 2
    x = amp * x / np.max(np.abs(x))
    pad = np.zeros(int(silence * SAMPLE_RATE))
    y = np.concatenate([pad, x, pad])
    return (y + noise * rng.standard_normal(len(y))).astype(np.float32)


def fake_measurement(arousal, voiced_s=2.0, snr=25.0):
    sig = prosody.audio_mod.SignalQuality(voiced_s + 0.6, voiced_s, snr, 1.0, 0.3, 0.3 + voiced_s)
    return prosody.Measurement(arousal, sig, prosody.VoiceFeatures(pitch_hz=150.0, pitch_spread_hz=20.0, loudness_db=-20.0))


@pytest.fixture
def raw():
    return prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([]))


@pytest.fixture
def based():
    return prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([]), baseline=True)


def test_config_flag_picks_the_mode(raw, tmp_path):
    assert raw.mode == "raw" and raw.sensor_file.name == "confusion_matrix.json"
    shutil.copytree(SENSOR, tmp_path / "s")
    cfg = json.loads((tmp_path / "s" / "predictor_config.json").read_text())
    cfg["baseline"] = True
    (tmp_path / "s" / "predictor_config.json").write_text(json.dumps(cfg))
    flagged = prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=FakeArousal([]))
    assert flagged.mode == "baseline" and flagged.sensor_file.name == "confusion_matrix_baseline.json"
    assert prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=FakeArousal([]), baseline=False).mode == "raw"


@pytest.mark.parametrize("a, expected", [(0.2, "low"), (0.399, "low"), (0.40, "mid"), (0.549, "mid"), (0.55, "high"), (0.9, "high")])
def test_raw_bins_full_weight_from_first_turn(raw, a, expected):
    est = raw.score(fake_measurement(a), "p1")
    assert est.bin == expected and est.weight == 1.0 and est.arousal_z is None and est.mode == "raw"
    assert est.cues[0].startswith("voice sounds")


def test_raw_mode_keeps_no_passenger_state(raw):
    raw.score(fake_measurement(0.3), "p1")
    raw.score(fake_measurement(0.3), "p1")
    assert raw.baselines() == {} and raw.baseline_of("p1") is None


def test_baseline_mode_before_and_after_baseline(based):
    assert based.sensor_file.name == "confusion_matrix_baseline.json"
    first = based.score(fake_measurement(0.45), "p1")
    # no baseline yet: z against the population mean (0.33 for audeering), reduced weight
    assert first.arousal_z == pytest.approx(0.12) and first.bin == "high" and first.weight == 0.5
    assert "no baseline" in first.cues[0]
    second = based.score(fake_measurement(0.47), "p1")
    assert second.baseline == pytest.approx(0.45) and second.weight == 1.0
    assert second.arousal_z == pytest.approx(0.02) and second.bin == "mid"
    third = based.score(fake_measurement(0.30), "p1")      # baseline = mean of first 2 turns = 0.46
    assert third.baseline == pytest.approx(0.46) and third.bin == "low"
    fourth = based.score(fake_measurement(0.70), "p1")     # baseline frozen after baseline_turns
    assert fourth.baseline == pytest.approx(0.46) and fourth.bin == "high"
    assert any("vs your baseline" in c for c in fourth.cues)
    # passengers are separate
    assert based.score(fake_measurement(0.45), "p2").weight == 0.5


def test_baseline_save_load_and_forget(based):
    based.score(fake_measurement(0.4), "p1")
    saved = based.baselines()
    other = prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([]), baseline=True)
    other.load_baselines(json.loads(json.dumps(saved)))
    assert other.baseline_of("p1") == pytest.approx(0.4)
    other.forget("p1")
    assert other.baseline_of("p1") is None


@pytest.mark.parametrize("m, reason", [
    (fake_measurement(None, voiced_s=0.0), "no speech"),
    (fake_measurement(0.5, voiced_s=0.5), "too little speech"),
    (fake_measurement(0.5, snr=2.0), "too noisy"),
])
def test_abstain_rules(raw, based, m, reason):
    for est in (raw.score(m, "p"), based.score(m, "p")):
        assert est.bin is None and est.weight == 0.0 and reason in est.abstain_reason
    assert based.baseline_of("p") is None  # an abstained clip never becomes the baseline


def test_odyssey_cutoffs_and_mismatch_warning(tmp_path):
    shutil.copytree(SENSOR, tmp_path / "s")
    fake = FakeArousal([])
    fake.name = "odyssey"
    est = prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=fake)
    assert est.cutoffs() == {"low_below": 0.38, "high_from": 0.55}
    assert not est.sensor_matches_backend()  # the placeholder matrix is tagged audeering


@pytest.fixture
def vad_on_tone(monkeypatch):
    """Silero VAD (tested upstream) does not hear a synthetic tone as speech; mark the tone as speech."""
    monkeypatch.setattr(prosody.audio_mod, "speech_segments", lambda pcm, **kw: [(0.3, 2.3)])


def test_calibrate_averages_every_usable_clip(vad_on_tone):
    # five neutral sentences, as in the recording kit's baseline set (more than baseline_turns = 2)
    based = prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([0.30, 0.32, 0.34, 0.36, 0.38]),
                                     baseline=True)
    based.calibrate("p1", [voice(2.0, seed=i) for i in range(5)])
    assert based.baseline_of("p1") == pytest.approx(0.34)
    assert len(based.baselines()["p1"]["features"]) == 5
    assert based.score(fake_measurement(0.36), "p1").baseline == pytest.approx(0.34)  # calibrated, not extended


def test_estimate_on_synthetic_audio(vad_on_tone):
    est = prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([0.6]))
    words = [("why", 0.4, 0.6), ("did", 0.7, 0.9), ("we", 1.0, 1.1), ("stop", 1.2, 1.6)]
    out = est.estimate(voice(2.0, f0=180), "p", words)
    assert out.bin == "high" and out.voiced_s > 1.0
    assert out.features.pitch_hz == pytest.approx(180, rel=0.1)
    assert out.features.rate_wps == pytest.approx(4 / 1.2)


def test_silence_abstains():
    est = prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([0.5]))
    out = est.estimate(np.zeros(SAMPLE_RATE * 2, dtype=np.float32), "p")
    assert out.bin is None and out.abstain_reason == "no speech detected"


def test_signal_quality_falls_with_noise():
    clean = voice(2.0, noise=0.001)
    noisy = voice(2.0, noise=0.2)
    segments = [(0.3, 2.3)]
    q_clean = signal_quality(clean, segments)
    q_noisy = signal_quality(noisy, segments)
    assert q_clean.snr_db > q_noisy.snr_db
    assert q_clean.quality >= q_noisy.quality
