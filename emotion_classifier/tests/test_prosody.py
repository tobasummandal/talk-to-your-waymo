"""ProsodyEstimator with a fake arousal model: the default baseline mode (each rider against their own
first questions), the selectable raw mode, and the loudness fallback for speech the VAD misses."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from speech import prosody
from speech import audio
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
    return prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([]), baseline=False)


@pytest.fixture
def based():
    return prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([]))  # the default mode


def test_baseline_mode_is_the_default(based, raw, tmp_path):
    assert based.mode == "baseline" and based.sensor_file.name == "confusion_matrix_baseline.json"
    assert raw.mode == "raw" and raw.sensor_file.name == "confusion_matrix.json"
    shutil.copytree(SENSOR, tmp_path / "s")
    cfg = json.loads((tmp_path / "s" / "predictor_config.json").read_text())
    cfg["baseline"] = False                               # a config can still select raw mode ...
    (tmp_path / "s" / "predictor_config.json").write_text(json.dumps(cfg))
    assert prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=FakeArousal([])).mode == "raw"
    assert prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=FakeArousal([]), baseline=True).mode == "baseline"
    del cfg["baseline"]                                   # ... and a config that says nothing means baseline
    (tmp_path / "s" / "predictor_config.json").write_text(json.dumps(cfg))
    assert prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=FakeArousal([])).mode == "baseline"


def test_shipped_config_defaults_to_the_rider_baseline():
    shipped = prosody.load_prosody_config()
    assert shipped["baseline"] is True
    bm = shipped["baseline_mode"]
    assert bm["baseline_turns"] >= 1 and 0 < bm["weight_before_baseline"] < 1
    for backend in shipped["backends"]:
        for section in ("baseline_mode", "raw_mode"):
            cut = shipped[section]["cutoffs"][backend]
            assert cut["low_below"] < cut["high_from"]
            name = prosody.mode_sensor_file(shipped[section], backend, shipped["backend"])
            assert (prosody.DEFAULT_SENSOR_DIR / name).exists()
        pop = bm["population_mean"]
        assert 0.1 < (pop[backend] if isinstance(pop, dict) else pop) < 0.6


def test_sensor_file_can_differ_per_backend(tmp_path):
    shutil.copytree(SENSOR, tmp_path / "s")
    cfg = json.loads((tmp_path / "s" / "predictor_config.json").read_text())
    cfg["baseline_mode"]["sensor_file"] = {"audeering": "confusion_matrix_baseline.json",
                                           "odyssey": "confusion_matrix_baseline_odyssey.json"}
    (tmp_path / "s" / "predictor_config.json").write_text(json.dumps(cfg))
    fake = FakeArousal([])
    fake.name = "odyssey"
    assert prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=fake).sensor_file.name == \
        "confusion_matrix_baseline_odyssey.json"
    assert prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=FakeArousal([])).sensor_file.name == \
        "confusion_matrix_baseline.json"
    other = FakeArousal([])
    other.name = "custom"                                 # unlisted backend: the default backend's file
    assert prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=other).sensor_file.name == \
        "confusion_matrix_baseline.json"


@pytest.mark.parametrize("a, expected", [(0.2, "low"), (0.399, "low"), (0.40, "mid"), (0.549, "mid"), (0.55, "high"), (0.9, "high")])
def test_raw_bins_full_weight_from_first_turn(raw, a, expected):
    est = raw.score(fake_measurement(a), "p1")
    assert est.bin == expected and est.weight == 1.0 and est.arousal_z is None and est.mode == "raw"
    assert est.cues[0].startswith("voice sounds")


def test_raw_mode_keeps_no_passenger_state(raw):
    raw.score(fake_measurement(0.3), "p1")
    raw.score(fake_measurement(0.3), "p1")
    assert raw.baselines() == {} and raw.baseline_of("p1") is None


def test_first_tense_question_sets_a_high_baseline(based):
    """The documented weakness: a rider already tense at the first questions reads calmer later."""
    first = based.score(fake_measurement(0.70), "p1")      # tense from the start: high vs the population mean
    assert first.bin == "high" and first.weight == 0.5
    based.score(fake_measurement(0.70), "p1")
    later = based.score(fake_measurement(0.68), "p1")      # still tense, but no higher than their own start
    assert later.baseline == pytest.approx(0.70) and later.bin == "mid"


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
    est = prosody.ProsodyEstimator(sensor_dir=tmp_path / "s", backend=fake, baseline=False)
    assert est.cutoffs() == {"low_below": 0.38, "high_from": 0.55}
    assert not est.sensor_matches_backend()  # the placeholder matrix is tagged audeering


@pytest.fixture
def vad_on_tone(monkeypatch):
    """Silero VAD (tested upstream) does not hear a synthetic tone as speech; mark the tone as speech."""
    monkeypatch.setattr(prosody.audio_mod, "speech_segments", lambda pcm, **kw: [(0.3, 2.3)])


def test_calibrate_averages_every_usable_clip(vad_on_tone):
    # optional: five neutral sentences instead of the first questions (more than baseline_turns = 2)
    based = prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([0.30, 0.32, 0.34, 0.36, 0.38]))
    based.calibrate("p1", [voice(2.0, seed=i) for i in range(5)])
    assert based.baseline_of("p1") == pytest.approx(0.34)
    assert len(based.baselines()["p1"]["features"]) == 5
    assert based.score(fake_measurement(0.36), "p1").baseline == pytest.approx(0.34)  # calibrated, not extended


def test_estimate_on_synthetic_audio(vad_on_tone):
    est = prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([0.6]), baseline=False)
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


# ---------------------------------------------------------------- loudness fallback (VAD misses loud speech)
def test_loud_segments_find_loud_stretches_only():
    loud = voice(1.5, amp=0.5, silence=0.5)           # ~-9 dBFS between half-second silences
    segs = audio.loud_segments(loud)
    assert len(segs) == 1
    (start, end), = segs
    assert start == pytest.approx(0.5, abs=0.05) and end == pytest.approx(2.0, abs=0.05)
    assert audio.loud_segments(voice(1.5, amp=0.005)) == []          # quiet speech level: the VAD's job
    assert audio.loud_segments(voice(0.15, amp=0.5)) == []           # a short bump is not speech
    assert audio.loud_segments(np.zeros(SAMPLE_RATE, dtype=np.float32)) == []


def test_loud_clip_the_vad_misses_is_scored_not_dropped():
    """Regression: Silero VAD finds no speech in some screamed clips (RAVDESS strong fear), and the
    channel used to abstain with "no speech detected". The VAD does not hear this synthetic tone as
    speech either, so it stands in for a scream."""
    assert prosody.audio_mod.speech_segments(voice(2.0, amp=0.5)) == []
    est = prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([0.8, 0.8]), baseline=False)
    m = est.analyze(voice(2.0, amp=0.5))
    assert m.speech_found_by == "loudness" and m.arousal == 0.8 and m.signal.voiced_s > 1.5
    out = est.score(m, "p")
    assert out.bin == "high" and out.abstain_reason is None
    assert any("found by loudness" in c for c in out.cues)
    # in the live pipeline a loud clip with no recognised words (a horn, a door) is still skipped
    no_words = est.score(est.analyze(voice(2.0, amp=0.5)), "p", words=[])
    assert no_words.bin is None and "no words" in no_words.abstain_reason


def test_quiet_clip_the_vad_misses_still_abstains():
    est = prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal([0.5]))
    out = est.estimate(voice(2.0, amp=0.005), "p")
    assert out.bin is None and out.abstain_reason == "no speech detected"


# ---------------------------------------------------------------- the live pipeline's word check on a loud clip
class FakeTranscriber:
    """Whisper with its VAD on hears nothing in the screamed clip (the same Silero model); with the VAD
    off it hears `words_without_vad`."""

    def __init__(self, words_without_vad, avg_logprob=-0.3, no_speech_prob=0.1):
        from speech.transcriber import Transcript

        self.Transcript, self.words_without_vad, self.calls = Transcript, words_without_vad, []
        self.avg_logprob, self.no_speech_prob = avg_logprob, no_speech_prob

    def transcribe(self, pcm16k, vad_filter=None):
        self.calls.append(vad_filter)
        if vad_filter is False and self.words_without_vad:
            text = " ".join(w for w, _, _ in self.words_without_vad)
            return self.Transcript(text, list(self.words_without_vad), self.avg_logprob, self.no_speech_prob)
        return self.Transcript("", [], float("-inf"), 1.0)


def _pipeline(transcriber, arousal):
    from speech.pipeline import SpeechPipeline

    est = prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=FakeArousal(arousal), baseline=False)
    return SpeechPipeline(transcriber=transcriber, prosody=est)


def test_pipeline_retranscribes_a_loud_clip_without_whisper_vad():
    """Regression: the loudness fallback found the scream, but Whisper's VAD dropped it, so the word
    check abstained on every such clip. A second pass without the VAD recovers the words."""
    words = [("Stop", 0.4, 0.8), ("the", 0.8, 0.9), ("car!", 0.9, 1.4)]
    asr = FakeTranscriber(words)
    turn = _pipeline(asr, [0.8]).process(voice(2.0, amp=0.5), passenger_id="p", t_start=10.0)
    assert asr.calls == [None, False]
    assert turn.transcript == "Stop the car!" and turn.words[0] == ("Stop", pytest.approx(10.4), pytest.approx(10.8))
    assert turn.audio_abstain_reason is None and turn.arousal_bin == "high"


def test_pipeline_loud_clip_with_no_words_even_without_vad_abstains():
    asr = FakeTranscriber([])
    turn = _pipeline(asr, [0.8]).process(voice(2.0, amp=0.5), passenger_id="p")
    assert asr.calls == [None, False]
    assert turn.arousal_bin is None and turn.audio_abstain_reason == "loud sound but no words recognised"


@pytest.mark.parametrize("avg_logprob, no_speech_prob", [(-0.7, 0.8), (-1.4, 0.2)])
def test_pipeline_loud_clip_with_only_untrusted_words_abstains(avg_logprob, no_speech_prob):
    """Regression: without its VAD Whisper hallucinates short text on noise ("Thank you." over a horn).
    Words the estimator would not trust (no-speech above 0.6 or logprob below -1, its defaults) must
    not count as speech for the loud-clip check, or the horn reads as a tense voice."""
    asr = FakeTranscriber([("Thank", 0.2, 0.5), ("you.", 0.5, 0.8)], avg_logprob, no_speech_prob)
    turn = _pipeline(asr, [0.8]).process(voice(2.0, amp=0.5), passenger_id="p")
    assert asr.calls == [None, False]
    assert turn.arousal_bin is None and turn.audio_abstain_reason == "loud sound but no words recognised"
    assert turn.transcript == "Thank you." and turn.no_speech_prob == no_speech_prob


def test_pipeline_does_not_retranscribe_a_loud_clip_the_channel_skips_anyway():
    """Regression: a short loud burst (a door, ~0.5 s) is under the 0.8 s speech minimum, so the
    voice channel skips it whatever the words. A VAD-off pass there only costs time and lets
    hallucinated text replace the empty transcript."""
    asr = FakeTranscriber([("Thank", 0.2, 0.5), ("you.", 0.5, 0.8)])
    turn = _pipeline(asr, [0.8]).process(voice(0.5, amp=0.5, silence=1.0), passenger_id="p")
    assert asr.calls == [None] and turn.transcript == ""
    assert turn.arousal_bin is None and turn.audio_abstain_reason.startswith("too little speech")


def test_pipeline_does_not_retranscribe_a_clip_the_vad_heard():
    asr = FakeTranscriber([("hello", 0.1, 0.4)])
    pipe = _pipeline(asr, [0.5])
    pipe.prosody.analyze = lambda pcm: fake_measurement(0.5)          # speech found by the VAD
    turn = pipe.process(voice(2.0), passenger_id="p")
    assert asr.calls == [None] and turn.transcript == ""
