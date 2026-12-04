"""GPT-2's pinned weights (saved_models/gpt2/weights.sha256) and the recogniser's device fallback, with
small stand-in files and a fake faster-whisper: no model is loaded."""

import hashlib
import shutil
from pathlib import Path

import pytest

import emotion_predictor as ep
from speech import transcriber as tr

EC_DIR = Path(__file__).resolve().parents[1]
GPT2 = EC_DIR / "saved_models" / "gpt2"


def gpt2_folder(tmp_path, weights=b"stand-in weights", pin=None):
    """A copy of saved_models/gpt2's small files, with stand-in weights and a pin for them."""
    d = tmp_path / "gpt2"
    d.mkdir()
    for f in GPT2.iterdir():
        if f.name != "model.safetensors" and f.is_file():
            shutil.copy(f, d / f.name)
    (d / "model.safetensors").write_bytes(weights)
    (d / ep.WEIGHTS_PIN_FILE).write_text(f"{pin or hashlib.sha256(weights).hexdigest()}  model.safetensors\n")
    return d


def test_committed_pin_matches_the_weights_on_disk():
    if not (GPT2 / "model.safetensors").exists():
        pytest.skip("GPT-2's weights are not in this checkout")
    assert set(ep.verify_pinned_weights(GPT2)) == {"model.safetensors"}


def test_matching_weights_pass(tmp_path):
    d = gpt2_folder(tmp_path)
    assert ep.verify_pinned_weights(d) == {"model.safetensors": hashlib.sha256(b"stand-in weights").hexdigest()}


def test_a_different_file_is_refused_before_loading(tmp_path, monkeypatch):
    d = gpt2_folder(tmp_path, pin="0" * 64)
    monkeypatch.setitem(ep._PREDICTORS, "gpt2", lambda *a: pytest.fail("must not load unpinned weights"))
    with pytest.raises(ep.WeightsMismatchError) as e:
        ep.load_predictor(d)
    msg = str(e.value)
    assert "0" * 64 in msg and hashlib.sha256(b"stand-in weights").hexdigest() in msg and "confusion matrices" in msg
    assert isinstance(e.value, ep.ModelNotAvailableError)  # callers that skip a missing model skip this too


def test_missing_weights_still_say_how_to_get_them(tmp_path):
    d = gpt2_folder(tmp_path)
    (d / "model.safetensors").unlink()
    with pytest.raises(ep.ModelNotAvailableError, match="weights not found") as e:
        ep.load_predictor(d)
    assert "get the file from the team" in str(e.value)


def test_folders_without_a_pin_are_not_checked(tmp_path):
    assert ep.verify_pinned_weights(tmp_path) == {}


# ---------------------------------------------------------------- recogniser device
class FakeWhisper:
    fail_on = set()            # devices that cannot load
    fail_transcribe_on = set()  # devices that load but fail at the first transcription

    def __init__(self, size, device, **kw):
        if device in self.fail_on:
            raise RuntimeError(f"unsupported device {device}")
        self.device = device

    def transcribe(self, audio, **kw):
        if self.device in self.fail_transcribe_on:
            raise RuntimeError("MPS kernel failed")
        return iter([]), None


@pytest.fixture
def fake_whisper(monkeypatch):
    import faster_whisper

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisper)
    FakeWhisper.fail_on, FakeWhisper.fail_transcribe_on = set(), set()
    return FakeWhisper


def test_requested_device_is_used(fake_whisper):
    t = tr.Transcriber("small.en", device="mps")
    assert t.device == "mps" and t.device_note is None and t.model.device == "mps"


def test_falls_back_to_cpu_when_the_device_cannot_load(fake_whisper):
    fake_whisper.fail_on = {"mps"}
    t = tr.Transcriber("small.en", device="mps")
    assert t.device == "cpu" and t.model.device == "cpu" and "mps could not load" in t.device_note


def test_falls_back_to_cpu_when_the_device_fails_mid_ride(fake_whisper):
    fake_whisper.fail_transcribe_on = {"mps"}
    t = tr.Transcriber("small.en", device="mps")
    assert t.transcribe([0.0] * 1600).text == ""
    assert t.device == "cpu" and "mps failed while transcribing" in t.device_note


def test_cpu_failures_are_not_hidden(fake_whisper):
    fake_whisper.fail_on = {"cpu"}
    with pytest.raises(RuntimeError):
        tr.Transcriber("small.en", device="cpu")


def test_pipeline_passes_the_device_through(fake_whisper):
    from speech.pipeline import SpeechPipeline

    p = SpeechPipeline("small.en", audio=False, asr_device="mps")
    assert p.transcriber.device == "mps"
