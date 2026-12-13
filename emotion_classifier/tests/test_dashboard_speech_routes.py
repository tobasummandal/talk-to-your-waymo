"""Dashboard routes, run in-process with a fake classifier and no speech models."""

import base64
import json
import shutil
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

EC_DIR = Path(__file__).resolve().parents[1]
SENSOR = Path(__file__).resolve().parent / "fixtures" / "prosody_arousal"  # frozen copy of the ASSUMED placeholder
sys.path.insert(0, str(EC_DIR / "dashboard"))

import dashboard  # noqa: E402
from hmm import HMM  # noqa: E402
from speech import estimator, prosody  # noqa: E402


class FakePredictor:
    def __init__(self, label):
        self.label = label

    def predict_proba(self, text):
        return {e: (0.97 if e == self.label else 0.01) for e in ["anxious", "calm", "curious", "confused"]}


def use_sensor_dir(monkeypatch, sensor_dir):
    monkeypatch.setattr(prosody, "DEFAULT_SENSOR_DIR", sensor_dir)
    monkeypatch.setattr(estimator, "DEFAULT_SENSOR_DIR", sensor_dir)


@pytest.fixture
def server(monkeypatch):
    use_sensor_dir(monkeypatch, SENSOR)
    H = dashboard.DashboardHandler
    monkeypatch.setattr(H, "predictors", {"gpt2": FakePredictor("calm")})
    monkeypatch.setattr(H, "hmms", {"gpt2": HMM(EC_DIR / "saved_models" / "gpt2")})
    monkeypatch.setattr(H, "estimators", {})
    monkeypatch.setattr(H, "missing", [])
    monkeypatch.setattr(H, "speech", None)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_speech_step_without_speech_models(server):
    status, body = call(server + "/api/speech/step", {"audio_b64": base64.b64encode(b"x").decode(), "model": "gpt2"})
    assert status == 503 and "no-speech" in body["error"]
    assert call(server + "/api/speech/info") == (200, {"state": "off", "error": None})


def test_typed_step_still_requires_a_question(server):
    assert call(server + "/api/hmm/step", {"model": "gpt2"})[0] == 400


def test_multi_channel_replay_matches_legacy_for_typed_turns(server):
    legacy = call(server + "/api/hmm/step", {"question": "q", "model": "gpt2", "observations": ["anxious", "calm"]})[1]
    multi = call(server + "/api/hmm/step", {"question": "q", "model": "gpt2", "observations": [
        "anxious", {"observations": {"text": "calm"}, "weights": {}}]})[1]
    assert multi["belief"] == pytest.approx(legacy["belief"], abs=1e-12)
    assert multi["prior"] == pytest.approx(legacy["prior"], abs=1e-12)
    # gpt2 has temperature.json, so this typed question's observation is its calibrated probabilities
    obs = multi["obs"]["observations"]["text"]
    assert multi["obs"]["weights"] == {} and max(obs, key=obs.get) == "calm" and sum(obs.values()) == pytest.approx(1)
    assert obs == multi["probabilities"] and multi["evidence"] == "probabilities"
    assert obs["calm"] < 0.97  # softened from the fake predictor's 0.97
    # replaying that observation gives the same belief as computing it again
    again = call(server + "/api/hmm/step", {"question": "q", "model": "gpt2", "observations": ["anxious", "calm", multi["obs"]]})[1]
    redo = call(server + "/api/hmm/step", {"question": "q", "model": "gpt2", "observations": ["anxious", "calm", "calm"]})[1]
    assert again["prior"] != pytest.approx(redo["prior"], abs=1e-6)  # soft evidence is not the hard label


def test_replay_with_a_voice_turn(server):
    voice_turn = {"observations": {"speech_text": "calm", "audio": "high"}, "weights": {}}
    with_voice = call(server + "/api/hmm/step", {"question": "q", "model": "gpt2", "observations": [voice_turn]})[1]
    text_only = call(server + "/api/hmm/step", {"question": "q", "model": "gpt2", "observations": ["calm"]})[1]
    assert with_voice["prior"]["anxious"] > text_only["prior"]["anxious"]
    assert with_voice["style"] in ("calm", "anxious") and "reason" in with_voice  # the multi-channel estimator answered


@pytest.mark.parametrize("bad", [[{"observations": {"audio": "loud"}}], [42], [{"observations": {"voice": "high"}}]])
def test_bad_history_is_a_400(server, bad):
    assert call(server + "/api/hmm/step", {"question": "q", "model": "gpt2", "observations": bad})[0] == 400


def test_hmm_info_lists_audio_sensor(server):
    info = call(server + "/api/hmm/info")[1]
    assert info["audio_sensor"]["observations"] == ["low", "mid", "high"]
    assert info["audio_sensor"]["status"] == "ASSUMED"
    assert info["speech"]["state"] == "off"


@pytest.mark.parametrize("config_baseline, flag, expected", [
    (True, None, "confusion_matrix_baseline.json"),    # the shipped default: baseline mode
    (True, False, "confusion_matrix.json"),             # dashboard --raw
    (False, None, "confusion_matrix.json"),             # a config that says raw
    (False, True, "confusion_matrix_baseline.json"),    # dashboard --baseline over such a config
])
def test_estimators_built_while_speech_loads_follow_the_mode(server, monkeypatch, tmp_path, config_baseline, flag,
                                                             expected):
    shutil.copytree(SENSOR, tmp_path / "s")
    cfg = json.loads((tmp_path / "s" / "predictor_config.json").read_text())
    cfg["baseline"] = config_baseline
    (tmp_path / "s" / "predictor_config.json").write_text(json.dumps(cfg))
    use_sensor_dir(monkeypatch, tmp_path / "s")
    monkeypatch.setattr(dashboard.DashboardHandler, "speech", dashboard.SpeechService("small.en", None, flag))
    info = call(server + "/api/hmm/info")[1]
    assert info["speech"]["state"] == "loading"
    assert info["audio_sensor"]["file"] == expected


def test_asr_robust_classifier_is_offered_with_its_transcript_sensor(server, monkeypatch):
    key = "transformer_encoder_asr"
    monkeypatch.setitem(dashboard.DashboardHandler.predictors, key, FakePredictor("calm"))
    monkeypatch.setitem(dashboard.DashboardHandler.hmms, key, HMM(EC_DIR / "saved_models" / key))
    models = {m["key"]: m for m in call(server + "/api/hmm/info")[1]["models"]}
    assert models[key]["speech_text_sensor"] == "asr"
