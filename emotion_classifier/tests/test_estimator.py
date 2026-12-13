"""EmotionEstimator: channels, abstain rules, incongruence, override, style."""

import json
from pathlib import Path

import pytest

from speech import estimator as est_mod
from speech.estimator import EmotionEstimator, incongruent
from speech.turn import SpeechTurn

EC_DIR = Path(__file__).resolve().parents[1]
SAVED = EC_DIR / "saved_models"
AUDIO = Path(__file__).resolve().parent / "fixtures" / "prosody_arousal" / "confusion_matrix.json"  # frozen placeholder


class FakePredictor:
    """Returns a fixed label for any text (records what it was asked)."""

    def __init__(self, label="calm"):
        self.label = label
        self.seen = []

    def predict_proba(self, text):
        self.seen.append(text)
        return {e: (0.97 if e == self.label else 0.01) for e in ["anxious", "calm", "curious", "confused"]}


def turn(text="Could you tell me how far the next stop is?", bin_="high", weight=1.0, logprob=-0.2, no_speech=0.01):
    return SpeechTurn(t_onset=0.2, t_end=3.0, transcript=text, asr_logprob=logprob, no_speech_prob=no_speech,
                      arousal=0.63 if bin_ else None, arousal_bin=bin_, audio_weight=weight if bin_ else 0.0,
                      voice_cues=["voice sounds tense / activated (arousal 0.63, 0.55 or above)"] if bin_ else [],
                      audio_abstain_reason=None if bin_ else "too little speech (0.5 s < 0.8 s)")


@pytest.fixture
def typed_only(tmp_path):
    """GPT-2's typed-text matrix alone: a classifier without confusion_matrix_asr.json, so spoken
    questions fall back to the typed sensor model (GPT-2 itself now has a transcript matrix)."""
    d = tmp_path / "gpt2_typed_only"
    d.mkdir()
    for name in ("predictor_config.json", "confusion_matrix.json"):
        (d / name).write_bytes((SAVED / "gpt2" / name).read_bytes())
    return d


@pytest.fixture
def estimator(typed_only):
    # GPT-2's matrices are in git even without its weights; a fake predictor stands in for the model
    return EmotionEstimator(typed_only, predictor=FakePredictor("calm"), audio_sensor=AUDIO)


def test_incongruence_rule():
    assert incongruent("calm", "high") and incongruent("curious", "high") and incongruent("anxious", "low")
    assert not incongruent("calm", "low") and not incongruent("anxious", "high") and not incongruent(None, "high")


def test_calm_words_tense_voice(estimator):
    r = estimator.observe_speech(turn())
    assert r["channels"]["text"]["label"] == "calm" and r["channels"]["audio"]["bin"] == "high"
    assert r["incongruent"] and r["most_likely"] == "calm"
    assert r["style"] == "anxious"                      # expected cost, not argmax (design doc 5.4)
    assert r["state"] == "calm" and r["confidence"] == r["belief"]["calm"]
    assert "keep this short" in r["reason"] and "voice sounds tense" in r["directive"]
    assert set(r) >= {"state", "confidence", "reason", "belief", "channels", "incongruent"}
    assert r["channels"]["text"]["sensor"] == "typed"  # this copy has no confusion_matrix_asr.json


def test_text_only_turn_matches_text_hmm(estimator):
    from hmm import HMM

    r = estimator.observe_speech(turn(bin_=None))
    h = HMM(SAVED / "gpt2")
    h.update("calm")
    assert r["belief"] == h.get_current_distribution()
    assert not r["channels"]["audio"]["used"] and "too little speech" in r["reason"]


def test_reduced_audio_weight_is_passed_on(estimator):
    full = estimator.observe_speech(turn(weight=1.0))["belief"]["anxious"]
    estimator.reset()
    half = estimator.observe_speech(turn(weight=0.5))
    assert half["weights"] == {"audio": 0.5} and half["belief"]["anxious"] < full


def test_unreliable_transcript_abstains_and_asks(estimator):
    r = estimator.observe_speech(turn(logprob=-1.6))
    assert r["channels"]["text"]["label"] is None and r["needs_confirmation"]
    assert "please confirm" in r["reason"]
    assert estimator.predictor.seen == []           # the classifier never saw the doubtful text
    r = estimator.observe_speech(turn(text="  "))
    assert r["needs_confirmation"] and r["observations"]["speech_text"] is None


def test_typed_question_uses_text_channel(estimator):
    r = estimator.observe_text("What's our ETA?")
    assert r["observations"] == {"text": "calm"} and not r["incongruent"]


def test_override_wins_and_is_logged(tmp_path):
    log = tmp_path / "overrides.jsonl"
    e = EmotionEstimator(SAVED / "gpt2", predictor=FakePredictor("calm"), audio_sensor=AUDIO, override_log=log)
    e.observe_speech(turn())
    e.set_override("curious")
    r = e.observe_speech(turn())
    assert r["state"] == r["style"] == "curious" and "you set curious" in r["reason"]
    events = [json.loads(line) for line in open(log)]
    assert len(events) == 2  # at set time (labels turn 1) and for turn 2 while pinned
    assert events[0]["observations"] == {"speech_text": "calm", "audio": "high"}
    assert events[0]["override"] == "curious"
    e.set_override(None)
    assert e.observe_speech(turn())["override"] is None
    with pytest.raises(ValueError):
        e.set_override("angry")


def test_restore_replays_history(estimator, typed_only):
    a = estimator.observe_speech(turn())
    b = estimator.observe_text("Why did we stop?")
    history = [{"observations": a["observations"], "weights": a["weights"]},
               {"observations": b["observations"], "weights": b["weights"]}]
    fresh = EmotionEstimator(typed_only, predictor=FakePredictor("calm"), audio_sensor=AUDIO)
    fresh.restore(history)
    assert fresh.hmm.get_current_distribution() == estimator.hmm.get_current_distribution()


def test_asr_matrix_is_used_when_present(tmp_path):
    import shutil

    shutil.copytree(SAVED / "gpt2", tmp_path / "m")
    data = json.loads((tmp_path / "m" / "confusion_matrix.json").read_text())
    data["counts"] = [[50, 20, 10, 20], [20, 50, 15, 15], [10, 20, 60, 10], [10, 10, 10, 70]]
    (tmp_path / "m" / est_mod.ASR_MATRIX).write_text(json.dumps(data))
    e = EmotionEstimator(tmp_path / "m", predictor=FakePredictor("calm"), audio_sensor=AUDIO)
    r = e.observe_speech(turn(bin_=None))
    assert r["channels"]["text"]["sensor"] == "asr"
    assert e.hmm.sensor_models["speech_text"] != e.hmm.sensor_models["text"]


def test_gpt2_uses_its_transcript_matrix_for_speech(estimator):
    e = EmotionEstimator(SAVED / "gpt2", predictor=FakePredictor("calm"), audio_sensor=AUDIO)
    assert e.speech_text_sensor == "asr"
    assert e.observe_speech(turn(bin_=None))["channels"]["text"]["sensor"] == "asr"
    assert e.hmm.sensor_models["speech_text"] != e.hmm.sensor_models["text"]


def test_typed_question_is_soft_evidence_when_the_model_is_calibrated():
    e = EmotionEstimator(SAVED / "gpt2", predictor=FakePredictor("calm"), audio_sensor=AUDIO)
    assert e.text_evidence == "probabilities" and e.text_temperature > 1
    r = e.observe_text("What's our ETA?")
    obs = r["observations"]["text"]
    assert isinstance(obs, dict) and obs == r["channels"]["text"]["probabilities"]
    assert max(obs, key=obs.get) == "calm" and obs["calm"] < 0.97 and sum(obs.values()) == pytest.approx(1)
    assert r["channels"]["text"]["evidence"] == "probabilities"
    # a spoken question still observes a label, with the transcript matrix
    s = e.observe_speech(turn(bin_=None))
    assert s["observations"]["speech_text"] == "calm" and s["channels"]["text"]["evidence"] == "label"


def test_uncalibrated_model_keeps_the_label(estimator):
    assert estimator.text_evidence == "label" and estimator.text_temperature == 1.0
    assert estimator.observe_text("What's our ETA?")["channels"]["text"]["probabilities"]["calm"] == pytest.approx(0.97)
