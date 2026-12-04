"""integration/emotion_server.py, in-process, with a fake classifier, recogniser and arousal model: no
model is downloaded or loaded. Needs only emotion_classifier's requirements (no X-CPS):

    python -m pytest integration/test_emotion_server.py
"""

import base64
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from integration import emotion_server as es
from speech import prosody
from speech.estimator import EmotionEstimator
from speech.pipeline import SpeechPipeline
from speech.transcriber import Transcript

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "emotion_classifier" / "saved_models"
SENSOR = ROOT / "emotion_classifier" / "tests" / "fixtures" / "prosody_arousal"
EMOTIONS = ["anxious", "calm", "curious", "confused"]


class FakePredictor:
    """'anxious' for questions with "hit", 'curious' for "how", else 'calm'."""

    def predict_proba(self, text):
        label = "anxious" if "hit" in text else "curious" if "how" in text.lower() else "calm"
        return {e: (0.94 if e == label else 0.02) for e in EMOTIONS}


class FakeArousal:
    name = "audeering"

    def __init__(self):
        self.values = []

    def arousal(self, pcm16k):
        return self.values.pop(0)


class FakeTranscriber:
    device, device_note = "cpu", None

    def __init__(self):
        self.next = []

    def transcribe(self, pcm16k, vad_filter=None):
        return self.next.pop(0)


def measurement(arousal):
    sig = prosody.audio_mod.SignalQuality(2.6, 2.0, 25.0, 1.0, 0.3, 2.3)
    return prosody.Measurement(arousal, sig, prosody.VoiceFeatures(pitch_hz=150.0, pitch_spread_hz=20.0,
                                                                   loudness_db=-20.0))


def wav_b64(seconds=1.0):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV")
    return base64.b64encode(buf.getvalue()).decode()


def new_estimator():
    return EmotionEstimator(SAVED / "gpt2_plain", predictor=FakePredictor(), audio_sensor=SENSOR / "confusion_matrix_baseline.json")


@pytest.fixture
def fakes(monkeypatch):
    arousal, asr = FakeArousal(), FakeTranscriber()
    pro = prosody.ProsodyEstimator(sensor_dir=SENSOR, backend=arousal)  # rider-baseline mode, as shipped
    pro.analyze = lambda pcm: measurement(arousal.values.pop(0))
    speech = es.SpeechService("small.en", "cpu", None, None)
    speech.pipeline, speech.state = SpeechPipeline(transcriber=asr, prosody=pro), "ready"
    H = es.EmotionHandler
    monkeypatch.setattr(H, "estimator", new_estimator())
    monkeypatch.setattr(H, "model_info", {"requested": "gpt2_plain", "fallback_reason": None})
    monkeypatch.setattr(H, "speech", speech)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", asr, arousal
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def url(fakes):
    return fakes[0]


def call(url, body=None, raw=None):
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def said(text, logprob=-0.2, no_speech=0.02):
    if not text:
        return Transcript("", [], float("-inf"), 1.0)  # what faster-whisper gives when it hears nothing
    words = [(w, 0.1 * i, 0.1 * i + 0.1) for i, w in enumerate(text.split())]
    return Transcript(text, words, logprob, no_speech)


# ---------------------------------------------------------------- typed and browser speech
def test_typed_step_is_the_estimators_result_replayed_over_the_history(url):
    history, questions = [], ["What is the car doing?", "Is it going to hit us?", "how does it decide?"]
    direct = new_estimator()
    for q in questions:
        status, r = call(url + "/api/emotion/text", {"text": q, "history": history})
        assert status == 200
        expected = direct.observe_text(q)
        for key in ("state", "style", "belief", "prior", "most_likely", "expected_costs", "directive", "reason",
                    "channels", "observations", "weights", "incongruent", "needs_confirmation"):
            assert r[key] == pytest.approx(expected[key]) if key in ("belief", "prior", "expected_costs") \
                else r[key] == expected[key], key
        assert r["obs"] == {"observations": expected["observations"], "weights": {}}
        assert isinstance(r["observations"]["text"], dict)  # gpt2_plain has temperature.json: soft evidence
        assert r["timings_ms"]["estimator"] >= 0 and r["text_model"] == "gpt2_plain"
        history.append(r["obs"])


def test_browser_speech_uses_the_transcript_sensor_and_the_voice_abstains(url):
    status, r = call(url + "/api/emotion/text", {"text": "Is it going to hit us?", "channel": "speech_text"})
    assert status == 200
    assert r["observations"] == {"speech_text": "anxious", "audio": None}
    assert r["channels"]["text"]["sensor"] == "asr"
    assert r["channels"]["audio"]["used"] is False and r["channels"]["audio"]["note"] == es.NO_AUDIO
    assert r["needs_confirmation"] is False


def test_pinned_state_wins_and_is_not_kept_by_the_server(url):
    r = call(url + "/api/emotion/text", {"text": "What is the car doing?", "pinned": "anxious"})[1]
    assert r["state"] == r["style"] == r["override"] == "anxious" and "you set anxious" in r["reason"]
    r = call(url + "/api/emotion/text", {"text": "What is the car doing?"})[1]
    assert r["override"] is None


@pytest.mark.parametrize("body", [
    {"text": ""},
    {"text": "q", "channel": "audio"},
    {"text": "q", "pinned": "angry"},
    {"text": "q", "history": "calm"},
    {"text": "q", "history": [{"observations": {"voice": "high"}}]},
    {"text": "q", "history": [{"observations": {"audio": "loud"}}]},
    {"text": "q", "history": [{"observations": {"audio": "high"}, "weights": {"audio": 3}}]},
    {"text": "q", "history": [42]},
    {"text": "q", "history": [{"observations": {"text": {"anxious": 1.0}}}]},
    {"text": "q", "history": [{"observations": {"text": {"anxious": 2, "calm": 0, "curious": 0, "confused": 0}}}]},
])
def test_bad_requests_are_400(url, body):
    status, r = call(url + "/api/emotion/text", body)
    assert status == 400 and r["error"]


def test_not_json_is_400_and_an_oversized_body_413(url, monkeypatch):
    assert call(url + "/api/emotion/text", raw=b"{nope")[0] == 400
    monkeypatch.setattr(es, "MAX_BODY_BYTES", 10)
    assert call(url + "/api/emotion/text", {"text": "a long enough question"})[0] == 413


# ---------------------------------------------------------------- recorded speech
def test_speech_step_fuses_transcript_and_voice_at_half_weight_first(fakes):
    url, asr, arousal = fakes
    asr.next, arousal.values = [said("Is it going to hit us?")], [0.60]
    status, r = call(url + "/api/emotion/speech", {"audio_b64": wav_b64(), "t_start": 12.0})
    assert status == 200 and r["needs_confirmation"] is False
    assert r["transcript"] == "Is it going to hit us?" and r["words"][0][1] == pytest.approx(12.0)
    # no baseline yet: z against the population mean (0.335), so 0.60 is "high", at weight 0.5
    assert r["bin"] == "high" and r["weight"] == 0.5
    assert r["obs"] == {"observations": {"speech_text": "anxious", "audio": "high"}, "weights": {"audio": 0.5}}
    assert r["baseline"]["arousal"] == [0.60] and r["asr_device"] == "cpu"
    direct = new_estimator()
    from speech.turn import SpeechTurn

    expected = direct.observe_speech(SpeechTurn(**r["turn"]))
    assert r["belief"] == pytest.approx(expected["belief"])

    # the next question, with that baseline: full weight, z against this rider
    asr.next, arousal.values = [said("What is the car doing?")], [0.61]
    r2 = call(url + "/api/emotion/speech", {"audio_b64": wav_b64(), "history": [r["obs"]], "baseline": r["baseline"]})[1]
    assert r2["weight"] == 1.0 and r2["arousal_z"] == pytest.approx(0.01) and r2["bin"] == "mid"
    assert r2["baseline"]["arousal"] == [0.60, 0.61]


@pytest.mark.parametrize("transcript", [said(""), said("is it hit", logprob=-1.5)])
def test_untrusted_words_need_confirmation_then_count_once(fakes, transcript):
    url, asr, arousal = fakes
    asr.next, arousal.values = [transcript], [0.60]
    status, r = call(url + "/api/emotion/speech", {"audio_b64": wav_b64()})
    assert status == 200 and r["needs_confirmation"] is True
    assert r["observations"]["speech_text"] is None and r["channels"]["text"]["used"] is False
    assert (r["asr_logprob"] is None) == (transcript.text == "")
    assert "Infinity" not in json.dumps(r)  # an empty transcript's -inf log-probability is sent as null

    history = [{"observations": {"text": "calm"}, "weights": {}}]
    status, c = call(url + "/api/emotion/confirm", {"turn": r["turn"], "text": "Is it going to hit us?",
                                                     "history": history})
    assert status == 200 and c["needs_confirmation"] is False and c["confirmed"] is True
    assert c["obs"] == {"observations": {"speech_text": "anxious", "audio": "high"}, "weights": {"audio": 0.5}}
    direct = new_estimator()
    direct.restore(history)
    from speech.turn import SpeechTurn

    trusted = SpeechTurn(**{**r["turn"], "transcript": "Is it going to hit us?", "asr_logprob": 0.0,
                            "no_speech_prob": 0.0})
    expected = direct.observe_speech(trusted)
    assert c["belief"] == pytest.approx(expected["belief"])
    assert len(direct.turns) == 2  # one update for the confirmed question, on both channels


def test_override_log_has_one_label_per_counted_question_under_a_pin(fakes, tmp_path, monkeypatch):
    url, asr, arousal = fakes
    log = tmp_path / "labels.jsonl"
    monkeypatch.setattr(es.EmotionHandler.estimator, "override_log", log)
    lines = lambda: [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    asr.next, arousal.values = [said("")], [0.60]
    r = call(url + "/api/emotion/speech", {"audio_b64": wav_b64(), "pinned": "anxious"})[1]
    assert r["needs_confirmation"] is True and lines() == []  # not counted, so not a label

    asr.next, arousal.values = [said("")], [0.60]
    r = call(url + "/api/emotion/speech", {"audio_b64": wav_b64(), "pinned": "anxious"})[1]
    c = call(url + "/api/emotion/confirm", {"turn": r["turn"], "text": "Is it going to hit us?", "pinned": "anxious"})[1]
    assert c["confirmed"] is True
    assert [(e["override"], e["transcript"], e["observations"]) for e in lines()] == \
        [("anxious", "Is it going to hit us?", {"speech_text": "anxious", "audio": "high"})]

    call(url + "/api/emotion/text", {"text": "What is the car doing?", "pinned": "calm"})
    call(url + "/api/emotion/text", {"text": "What is the car doing?"})
    assert [e["override"] for e in lines()] == ["anxious", "calm"]


def test_confirm_rejects_a_tampered_turn(url):
    assert call(url + "/api/emotion/confirm", {"turn": {"arousal_bin": "loud"}, "text": "q"})[0] == 400
    assert call(url + "/api/emotion/confirm", {"turn": {"evil": 1}, "text": "q"})[0] == 400
    assert call(url + "/api/emotion/confirm", {"turn": {"audio_weight": 0.5}, "text": ""})[0] == 400


def test_speech_bad_input(url):
    assert call(url + "/api/emotion/speech", {"audio_b64": "not base64!"})[0] == 400
    assert call(url + "/api/emotion/speech", {"audio_b64": base64.b64encode(b"garbage").decode()})[0] == 400
    assert call(url + "/api/emotion/speech", {"audio_b64": wav_b64(0.05)})[0] == 400  # too short
    assert call(url + "/api/emotion/speech", {"audio_b64": wav_b64(), "baseline": {"arousal": ["x"]}})[0] == 400
    assert call(url + "/api/emotion/speech", {"audio_b64": wav_b64(),
                                              "baseline": {"arousal": [0.5], "features": [{"evil": 1}]}})[0] == 400


def test_speech_while_loading_or_off_is_503(url, monkeypatch):
    monkeypatch.setattr(es.EmotionHandler, "speech", es.SpeechService("small.en", "mps", None, None))
    status, r = call(url + "/api/emotion/speech", {"audio_b64": wav_b64()})
    assert status == 503 and r["state"] == "loading"
    monkeypatch.setattr(es.EmotionHandler, "speech", None)
    status, r = call(url + "/api/emotion/speech", {"audio_b64": wav_b64()})
    assert status == 503 and "no-speech" in r["error"]


# ---------------------------------------------------------------- info and static files
def test_info_matrices_are_the_files_on_disk(url):
    info = call(url + "/api/emotion/info")[1]
    for kind, name in (("typed", "confusion_matrix.json"), ("asr", "confusion_matrix_asr.json")):
        on_disk = json.loads((SAVED / "gpt2_plain" / name).read_text())
        assert info["text_sensor"][kind]["counts"] == on_disk["counts"]
        assert info["text_sensor"][kind]["accuracy"] == on_disk["accuracy"]
    audio = json.loads((SENSOR / "confusion_matrix_baseline.json").read_text())
    assert info["audio_sensor"]["counts"] == audio["counts"] and info["observation_names"]["audio"] == ["low", "mid", "high"]
    assert info["text_model"]["key"] == "gpt2_plain" and info["text_model"]["speech_text_sensor"] == "asr"
    assert info["style_directives"]["anxious"].startswith("At most 2 short sentences")
    assert info["speech"]["state"] == "ready" and info["speech"]["mode"] == "baseline"
    row = info["sensor_models"]["text"]["anxious"]
    assert sum(row.values()) == pytest.approx(1.0)


def test_root_redirects_to_mock_d_and_mocks_are_served(url):
    req = urllib.request.Request(url + "/")
    opener = urllib.request.build_opener(type("NoRedirect", (urllib.request.HTTPRedirectHandler,),
                                              {"redirect_request": lambda *a, **k: None}))
    with pytest.raises(urllib.error.HTTPError) as e:
        opener.open(req)
    assert e.value.code == 302 and e.value.headers["Location"] == es.PAGE
    with urllib.request.urlopen(url + es.PAGE) as r:
        assert r.status == 200 and b"Ride Dashboard" in r.read() and "text/html" in r.headers["Content-Type"]
    with urllib.request.urlopen(url + "/mocks/mock-d-data/fake-backend.js") as r:
        assert r.status == 200


@pytest.mark.parametrize("path", ["/mocks/../integration/emotion_server.py", "/mocks/%2e%2e/README.md",
                                  "/mocks/", "/mocks/nope.html", "/emotion_classifier/hmm.py"])
def test_only_files_inside_mocks_are_served(url, path):
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(url + path)
    assert e.value.code == 404


# ---------------------------------------------------------------- start-up
def test_text_model_is_gpt2_plain_with_no_fallback(monkeypatch):
    loaded = []

    def fake_load(path):
        loaded.append(path.name)
        if path.name == "gpt2_plain":
            raise es.emotion_predictor.WeightsMismatchError("not the pinned file")
        return FakePredictor()

    monkeypatch.setattr(es.emotion_predictor, "load_predictor", fake_load)
    with pytest.raises(SystemExit) as e:
        es.load_text_model()
    assert loaded == ["gpt2_plain"] and "pinned" in str(e.value) and "install.py" in str(e.value)


def test_finite_turns_infinities_into_null():
    assert es.finite({"a": [float("-inf"), 1.5, np.float32(0.25)], "b": float("nan"), "c": True}) == \
        {"a": [None, 1.5, 0.25], "b": None, "c": True}
