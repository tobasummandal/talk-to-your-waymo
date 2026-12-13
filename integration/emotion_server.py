"""Local emotion server for mock D: the real classifier, HMM and voice channel behind the ride dashboard.

Serves `mocks/` (so mock D and its data load from the same origin, with no CORS) and answers mock D's
emotion requests with the team's code, unchanged: Kate's text classifier (retrained) and HMM, and Justin's
speech pipeline (recogniser + vocal arousal) and cost-based style, through
`speech.estimator.EmotionEstimator`. X-CPS answers stay scripted in the page.

    python -m integration.emotion_server              # then open http://127.0.0.1:8765/
    python -m integration.emotion_server --asr-device cpu --no-speech

Defaults: GPT-2 retrained with questions without helper cues (saved_models/gpt2_plain,
tools/train_gpt2_plain.py), temperature-scaled, for the words (the server does not start without its
pinned weights, which come with the data zip; there is no fallback model), faster-whisper small.en on the Apple GPU ("mps"; falls back
to the CPU), the audeering arousal model in rider-baseline mode. Every model loads and runs once at
start-up, so the first question does not pay the cold start. Speech loads in the background; the page
can ask typed questions meanwhile.

Routes (all stateless: the page sends the ride's earlier turns and the voice baseline every time):

    GET  /                       -> mock D (/mocks/mock-d-dashboard.html)
    GET  /mocks/...              -> the files in mocks/
    GET  /api/emotion/info       -> model names, HMM parameters, sensor models, directives, speech state
    POST /api/emotion/text       {text, channel: "text"|"speech_text", history, pinned}
    POST /api/emotion/speech     {audio_b64, history, baseline, passenger, pinned, t_start}
    POST /api/emotion/confirm    {turn, text, history, pinned}

Each POST returns the estimator's full result (state, belief, prior, channels, style, directive,
reason, ...) plus `obs` (this turn's {observations, weights}, for the page's history) and
`timings_ms`. A spoken question whose transcript is empty or untrusted comes back with
`needs_confirmation: true`; the page asks "I heard: ... is that right?" and counts the question only
through /api/emotion/confirm.

Does not import integration.session (that imports X-CPS); needs only emotion_classifier's
requirements (requirements-speech.txt for spoken questions). Listens on 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import dataclasses
import json
import math
import mimetypes
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
EC_DIR = ROOT / "emotion_classifier"
if str(EC_DIR) not in sys.path:
    sys.path.insert(0, str(EC_DIR))

import emotion_predictor  # noqa: E402
import hmm_parameters  # noqa: E402
from speech import style as style_mod  # noqa: E402
from speech.estimator import AUDIO, SPEECH_TEXT, TEXT, EmotionEstimator, default_audio_sensor  # noqa: E402
from speech.prosody import VoiceFeatures  # noqa: E402
from speech.turn import SpeechTurn  # noqa: E402

SAVED_MODELS = EC_DIR / "saved_models"
MOCKS_DIR = ROOT / "mocks"
PAGE = "/mocks/mock-d-dashboard.html"
DEFAULT_PORT = 8765  # mock D's default live URL

TEXT_MODEL = "gpt2_plain"  # GPT-2 retrained with questions without helper cues, calibrated
NO_AUDIO = "browser/simulated speech: no audio"

MAX_TEXT = 1000
MAX_HISTORY = 500
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_BODY_BYTES = MAX_AUDIO_BYTES * 4 // 3 + 1024 * 1024
TURN_FIELDS = {f.name for f in dataclasses.fields(SpeechTurn)}
FEATURE_FIELDS = {f.name for f in dataclasses.fields(VoiceFeatures)}


class BadRequest(ValueError):
    pass


def finite(x):
    """JSON for the browser: NaN and infinities (an empty transcript's log-probability is -inf) become
    null, and numpy numbers plain floats."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    if isinstance(x, bool) or x is None or isinstance(x, (str, int)):
        return x
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    return f if math.isfinite(f) else None


# ---------------------------------------------------------------- models
def matrix_file(path):
    """A confusion-matrix file as the page shows it (None if absent)."""
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"file": str(path.relative_to(ROOT)), "counts": data["counts"], "accuracy": data.get("accuracy"),
            "n_test": data.get("n_test"), "observations": data.get("observations", data["emotions"]),
            "status": data.get("status"), "measured_on": data.get("measured_on")}


def load_text_model(preferred=TEXT_MODEL):
    """(model key, predictor, None). No fallback: the system uses one classifier everywhere, so a missing
    or changed weights file stops the server with the reason rather than switching models quietly. The
    third value (the page's `fallback_reason`) is always None."""
    try:
        return preferred, emotion_predictor.load_predictor(SAVED_MODELS / preferred), None
    except emotion_predictor.ModelNotAvailableError as e:
        raise SystemExit(f"The emotion classifier {preferred} cannot be loaded: {e}\n"
                         "Its weights come with ttyw-data.zip: run `python install.py --skip-packages` (SETUP.md).")


def warm_clip(seconds=2.0):
    """Quiet noise, enough to run every stage of the speech models once (no audio file needed)."""
    import numpy as np

    return (0.01 * np.random.default_rng(0).standard_normal(int(16000 * seconds))).astype(np.float32)


class SpeechService:
    """The speech pipeline, loaded and warmed in a background thread so typed questions work at once.

    state: "off" (--no-speech), "loading", "ready" or "error" (with the reason)."""

    def __init__(self, asr_model, asr_device, arousal_backend, baseline):
        self.options = {"asr_model": asr_model, "asr_device_requested": asr_device,
                        "arousal_backend": arousal_backend, "baseline": baseline}
        self.state, self.error, self.pipeline, self.warm_ms = "loading", None, None, {}

    def load(self, lock=None):
        try:
            from speech.pipeline import SpeechPipeline

            print("Loading speech models ...", flush=True)
            pipeline = SpeechPipeline(asr_model=self.options["asr_model"], asr_device=self.options["asr_device_requested"],
                                      arousal_backend=self.options["arousal_backend"], baseline=self.options["baseline"])
            with lock or threading.Lock():
                self.warm_ms = warm_speech(pipeline)
            self.pipeline, self.state = pipeline, "ready"
            note = pipeline.transcriber.device_note
            print(f"Speech ready: {self.options['asr_model']} on {pipeline.transcriber.device}"
                  f"{' (' + note + ')' if note else ''}, warm-up {self.warm_ms}", flush=True)
        except Exception as e:  # missing package, no network for the first download, ...
            self.state, self.error = "error", f"{type(e).__name__}: {e}"
            print(f"  Speech input unavailable: {self.error}", flush=True)

    def info(self):
        out = {"state": self.state, "error": self.error, **self.options, "warm_ms": self.warm_ms}
        p = self.pipeline
        if p is not None:
            out.update({"asr_device": p.transcriber.device, "asr_device_note": p.transcriber.device_note,
                        "load_ms": {k: round(v) for k, v in p.load_ms.items()}})
            if p.prosody is not None:
                out.update({"arousal_backend": p.prosody.backend_name, "mode": p.prosody.mode,
                            "sensor_file": p.prosody.sensor_file.name, "cutoffs": p.prosody.cutoffs(),
                            "baseline_turns": p.prosody.config["baseline_mode"]["baseline_turns"]})
        return out


def warm_speech(pipeline):
    """Run the recogniser (without the VAD, so the decoder runs), the arousal model and the voice cues
    once each; the first call of each is several times slower than later ones."""
    import io

    import soundfile as sf

    from speech.audio import load_audio

    pcm, out = warm_clip(), {}
    t = time.perf_counter()
    wav = io.BytesIO()
    sf.write(wav, pcm, 16000, format="WAV")
    load_audio(wav.getvalue())  # the first decode pays soundfile's and scipy's imports
    import av  # noqa: F401  (PyAV decodes WebM/MP3 uploads)
    out["decode"] = round((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    pipeline.transcriber.transcribe(pcm, vad_filter=False)
    out["asr"] = round((time.perf_counter() - t) * 1000)
    if pipeline.prosody is not None:
        t = time.perf_counter()
        pipeline.prosody.model.arousal(pcm)
        pipeline.prosody.analyze(pcm)
        out["arousal_and_cues"] = round((time.perf_counter() - t) * 1000)
    return out


# ---------------------------------------------------------------- request checks
def parse_history(raw, est):
    """The page's counted turns, each {"observations": {channel: obs}, "weights": {channel: w}}."""
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_HISTORY:
        raise BadRequest(f"'history' must be a list of at most {MAX_HISTORY} turns.")
    history = []
    for t in raw:
        if not isinstance(t, dict) or not isinstance(t.get("observations"), dict):
            raise BadRequest("Each history turn must be {observations: {channel: label or probabilities}, weights: {...}}.")
        obs = {}
        for ch, o in t["observations"].items():
            if ch not in est.hmm.observation_names:
                raise BadRequest(f"Unknown channel {ch!r} in history; expected one of {list(est.hmm.observation_names)}.")
            try:  # a label, or a typed question's probabilities {emotion: p}
                est.hmm.check_observation(ch, o)
            except (ValueError, TypeError):
                raise BadRequest(f"Unknown observation {o!r} on channel {ch!r}.") from None
            obs[ch] = o
        weights = t.get("weights") or {}
        if not isinstance(weights, dict) or any(
                ch not in obs or isinstance(w, bool) or not isinstance(w, (int, float)) or not 0 <= w <= 1
                for ch, w in weights.items()):
            raise BadRequest("History 'weights' must map that turn's channels to numbers between 0 and 1.")
        history.append({"observations": obs, "weights": {ch: float(w) for ch, w in weights.items()}})
    return history


def parse_pinned(raw):
    if raw in (None, ""):
        return None
    if raw not in style_mod.EMOTIONS:
        raise BadRequest(f"'pinned' must be one of {style_mod.EMOTIONS} or null.")
    return raw


def parse_text(raw):
    text = str(raw or "").strip()[:MAX_TEXT]
    if not text:
        raise BadRequest("Send the question in 'text'.")
    return text


def parse_turn(raw):
    """A SpeechTurn the speech route returned, sent back with the passenger's confirmed words."""
    if not isinstance(raw, dict) or not raw:
        raise BadRequest("'turn' must be the turn object /api/emotion/speech returned.")
    unknown = set(raw) - TURN_FIELDS
    if unknown:
        raise BadRequest(f"Unknown turn fields: {sorted(unknown)}.")
    fields = {k: v for k, v in raw.items()}
    fields.setdefault("t_onset", 0.0)
    fields.setdefault("t_end", 0.0)
    fields.setdefault("transcript", "")
    if fields.get("arousal_bin") not in (None, "low", "mid", "high"):
        raise BadRequest("turn.arousal_bin must be low, mid, high or null.")
    w = fields.get("audio_weight", 0.0)
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not 0 <= w <= 1:
        raise BadRequest("turn.audio_weight must be a number between 0 and 1.")
    for k in ("arousal", "arousal_z"):
        if fields.get(k) is not None and (isinstance(fields[k], bool) or not isinstance(fields[k], (int, float))):
            raise BadRequest(f"turn.{k} must be a number or null.")
    if not isinstance(fields.get("voice_cues", []), list) or not isinstance(fields.get("words", []), list):
        raise BadRequest("turn.voice_cues and turn.words must be lists.")
    return SpeechTurn(**fields)


def parse_baseline(raw):
    """The rider's voice baseline as the previous reply returned it: {arousal: [...], features: [...]}."""
    if raw in (None, {}):
        return None
    def number(v, none_ok=False):
        return (v is None and none_ok) or (not isinstance(v, bool) and isinstance(v, (int, float)))

    if (not isinstance(raw, dict) or not isinstance(raw.get("arousal"), list)
            or not isinstance(raw.get("features", []), list) or len(raw["arousal"]) > 50
            or not all(number(a) for a in raw["arousal"])
            or not all(isinstance(f, dict) and set(f) <= FEATURE_FIELDS and all(number(v, True) for v in f.values())
                       for f in raw.get("features", []))):
        raise BadRequest("'baseline' must be {arousal: [numbers], features: [voice features]} from an earlier reply.")
    return {"arousal": [float(a) for a in raw["arousal"]], "features": list(raw.get("features", []))}


# ---------------------------------------------------------------- the server
class EmotionHandler(BaseHTTPRequestHandler):
    estimator = None      # EmotionEstimator for the text model in use (shared; one request at a time)
    model_info = {}       # which text model, and why if it is the fallback
    speech = None         # SpeechService, or None with --no-speech
    model_lock = threading.Lock()  # PyTorch models and the estimator's HMM are not shared across threads
    server_version = "EmotionServer/1"

    # ---------------- plumbing
    def log_message(self, format, *args):
        pass  # keep the terminal quiet

    def _send(self, status, body, content_type, extra_headers=None):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, status, payload):
        self._send(status, json.dumps(finite(payload), default=float, allow_nan=False), "application/json; charset=utf-8")

    # ---------------- GET
    def do_GET(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        if path in ("/", "/index.html"):  # keeps the query (?drive=nu_02&t=30)
            self._send(302, b"", "text/plain", {"Location": PAGE + ("?" + url.query if url.query else "")})
        elif path == "/api/emotion/info":
            self._json(200, self.info())
        elif path.startswith("/mocks/"):
            self._static(path[len("/mocks/"):])
        else:
            self._json(404, {"error": "not found"})

    do_HEAD = do_GET

    def _static(self, rel):
        base = MOCKS_DIR.resolve()
        target = (base / rel).resolve()
        if base not in target.parents or not target.is_file():
            self._json(404, {"error": "not found"})
            return
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    @classmethod
    def info(cls):
        est = cls.estimator
        model_dir = est.text_model_dir
        audio = matrix_file(est.audio_sensor)
        return {
            "server": "integration/emotion_server.py",
            "text_model": {**cls.model_info, "key": est.text_model_name,
                           "speech_text_sensor": est.speech_text_sensor,
                           # typed questions: "probabilities" (calibrated, at this temperature) or "label"
                           "text_evidence": est.text_evidence, "temperature": est.text_temperature},
            "emotions": hmm_parameters._emotions(),
            "transitions": hmm_parameters.TRANSITIONS,
            "initial": hmm_parameters.INITIAL,
            "smoothing": 1.0,
            # what the HMM uses: sensor_models[channel][true][observed], smoothed
            "sensor_models": est.hmm.sensor_models,
            "observation_names": est.hmm.observation_names,
            "text_sensor": {"typed": matrix_file(model_dir / emotion_predictor.CONFUSION_MATRIX_FILE),
                            "asr": matrix_file(model_dir / "confusion_matrix_asr.json")},
            "audio_sensor": {**(audio or {}), "status": est.audio_sensor_status},
            "style_directives": style_mod.STYLE_DIRECTIVES,
            "cost": est.cost,
            "speech": cls.speech.info() if cls.speech else {"state": "off", "error": None},
        }

    # ---------------- POST
    def do_POST(self):
        routes = {"/api/emotion/text": self._text, "/api/emotion/speech": self._speech,
                  "/api/emotion/confirm": self._confirm}
        route = routes.get(urlsplit(self.path).path)
        if route is None:
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length > MAX_BODY_BYTES:
            self._json(413, {"error": "Request too large."})
            return
        t0 = time.perf_counter()
        try:
            if length < 0:
                raise BadRequest("Bad Content-Length.")
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise BadRequest("The body must be a JSON object.")
            status, payload = route(body)
        except (BadRequest, json.JSONDecodeError, UnicodeDecodeError) as e:
            self._json(400, {"error": str(e)})
            return
        except Exception as e:  # a model failing: say so instead of dropping the connection
            self._json(500, {"error": f"{type(e).__name__}: {e}"})
            return
        if status == 200:
            payload.setdefault("timings_ms", {})["server_total"] = round((time.perf_counter() - t0) * 1000, 2)
        self._json(status, payload)

    def _step(self, history, pinned, observe):
        """Replay the ride, then observe this turn, under the model lock. The override is set without
        set_override's own log line, and with --override-log a turn under a pin is logged only once it
        counts (a spoken question that needs confirmation is logged by /confirm, not here)."""
        est = self.estimator
        est.reset()
        try:
            est.restore(history)
        except ValueError as e:
            raise BadRequest(str(e)) from e
        log, est.override_log = est.override_log, None
        est.override = pinned
        try:
            t = time.perf_counter()
            r = observe(est)
            r["timings_ms"] = {"estimator": round((time.perf_counter() - t) * 1000, 2)}
        finally:
            est.override, est.override_log = None, log
        if log is not None and pinned is not None and not r["needs_confirmation"]:
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(est.override_events[-1]) + "\n")
        r["obs"] = {"observations": r["observations"], "weights": r["weights"]}
        r["text_model"] = est.text_model_name
        return r

    def _text(self, body):
        """A typed question ("text"), or the words of simulated or browser-recognised speech
        ("speech_text": transcript sensor model, and the voice channel abstains: no audio reached us)."""
        text = parse_text(body.get("text"))
        channel = body.get("channel") or TEXT
        if channel not in (TEXT, SPEECH_TEXT):
            raise BadRequest("'channel' must be 'text' or 'speech_text'.")
        pinned = parse_pinned(body.get("pinned"))
        with self.model_lock:
            history = parse_history(body.get("history"), self.estimator)
            if channel == TEXT:
                r = self._step(history, pinned, lambda est: est.observe_text(text))
            else:
                turn = SpeechTurn(t_onset=0.0, t_end=0.0, transcript=text, audio_abstain_reason=NO_AUDIO)
                r = self._step(history, pinned, lambda est: est.observe_speech(turn))
        r["channel"] = channel
        return 200, r

    def _speech_unavailable(self):
        state = self.speech.state if self.speech else "off"
        reason = (self.speech.error if self.speech else None) or {
            "loading": "The speech models are still loading; try again in a moment.",
            "off": "The emotion server was started with --no-speech."}.get(state, "Speech input is unavailable.")
        return 503, {"error": reason, "state": state}

    def _speech(self, body):
        """A recorded question: transcript and voice arousal in parallel, then both channels in the HMM."""
        if not self.speech or self.speech.state != "ready":
            return self._speech_unavailable()
        try:
            audio = base64.b64decode(str(body.get("audio_b64") or ""), validate=True)
        except (binascii.Error, ValueError) as e:
            raise BadRequest("'audio_b64' must be base64-encoded audio.") from e
        if not audio or len(audio) > MAX_AUDIO_BYTES:
            raise BadRequest("Send one short recording (up to 25 MB).")
        passenger = str(body.get("passenger") or "passenger")[:64]
        pinned = parse_pinned(body.get("pinned"))
        baseline = parse_baseline(body.get("baseline"))
        t_start = body.get("t_start") or 0.0
        if isinstance(t_start, bool) or not isinstance(t_start, (int, float)):
            raise BadRequest("'t_start' must be a number (drive seconds when recording started).")

        from speech.audio import load_audio

        pipeline = self.speech.pipeline
        with self.model_lock:
            history = parse_history(body.get("history"), self.estimator)
            t0 = time.perf_counter()
            try:
                pcm = load_audio(audio)
            except Exception as e:
                raise BadRequest(f"Couldn't read that as audio ({type(e).__name__}). Send WAV, WebM, OGG, M4A or MP3.") from e
            decode_ms = (time.perf_counter() - t0) * 1000
            if len(pcm) < 1600:
                raise BadRequest("The recording is too short.")
            prosody = pipeline.prosody
            if prosody is not None:
                prosody.forget()
                if baseline and prosody.baseline_enabled:
                    prosody.load_baselines({passenger: baseline})
            t = time.perf_counter()
            turn = pipeline.process(pcm, passenger_id=passenger, t_start=float(t_start))
            speech_ms = (time.perf_counter() - t) * 1000
            r = self._step(history, pinned, lambda est: est.observe_speech(turn))
            new_baseline = prosody.baselines().get(passenger) if prosody is not None and prosody.baseline_enabled else None
            r["timings_ms"].update({"decode": round(decode_ms, 1), "speech_pipeline": round(speech_ms, 1),
                                    **{k: v for k, v in turn.timings_ms.items()}})
        r.update({
            "channel": "speech",
            "transcript": turn.transcript, "words": turn.words, "audio_s": round(len(pcm) / 16000, 2),
            "asr_logprob": turn.asr_logprob, "no_speech_prob": turn.no_speech_prob,
            "arousal": turn.arousal, "arousal_z": turn.arousal_z, "bin": turn.arousal_bin,
            "weight": turn.audio_weight, "cues": turn.voice_cues, "audio_abstain_reason": turn.audio_abstain_reason,
            "voice_mode": prosody.mode if prosody is not None else None,
            "asr_device": pipeline.transcriber.device,
            # what the page keeps for the next spoken question, once this one counts
            "baseline": new_baseline,
            # sent back to /api/emotion/confirm with the passenger's words
            "turn": {k: v for k, v in turn.to_dict().items() if k not in ("prosody", "timings_ms")},
        })
        return 200, r

    def _confirm(self, body):
        """The passenger confirmed (or corrected) the words of a spoken question that needed it: the
        same turn, now with a trusted transcript, gets one update on both channels."""
        turn = parse_turn(body.get("turn"))
        turn.transcript = parse_text(body.get("text"))
        turn.asr_logprob, turn.no_speech_prob = 0.0, 0.0
        pinned = parse_pinned(body.get("pinned"))
        with self.model_lock:
            history = parse_history(body.get("history"), self.estimator)
            r = self._step(history, pinned, lambda est: est.observe_speech(turn))
        r.update({"channel": "speech", "confirmed": True, "transcript": turn.transcript})
        return 200, r


def build(text_model=TEXT_MODEL, speech=None, override_log=None, baseline=None, arousal_backend=None):
    """Load the text model and the estimator, warm them, and set up the handler."""
    t = time.perf_counter()
    key, predictor, why = load_text_model(text_model)
    load_ms = (time.perf_counter() - t) * 1000
    sensor = default_audio_sensor(baseline=baseline, backend=arousal_backend)
    est = EmotionEstimator(SAVED_MODELS / key, predictor=predictor, audio_sensor=sensor, override_log=override_log)
    t = time.perf_counter()
    est.observe_text("Why did the car slow down just now?")  # warm-up: the first prediction is slower
    est.reset()
    pinned = emotion_predictor.WEIGHTS_PIN_FILE if (SAVED_MODELS / key / emotion_predictor.WEIGHTS_PIN_FILE).exists() else None
    EmotionHandler.estimator = est
    EmotionHandler.model_info = {"requested": text_model, "fallback_reason": why, "load_ms": round(load_ms),
                                 "warm_ms": round((time.perf_counter() - t) * 1000, 1),
                                 "weights_pinned": pinned is not None}
    EmotionHandler.speech = speech
    return EmotionHandler


def main(argv=None):
    ap = argparse.ArgumentParser(description="Emotion server for mock D (serves the page too).")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--text-model", default=TEXT_MODEL,
                    help="classifier folder under emotion_classifier/saved_models (default %(default)s, "
                         "GPT-2 retrained with questions without helper cues; gpt2 is Kate's original)")
    ap.add_argument("--no-speech", action="store_true", help="typed and browser-recognised questions only")
    ap.add_argument("--asr-model", default="small.en", help="faster-whisper size")
    ap.add_argument("--asr-device", default="mps", help="ctranslate2 device for the recogniser: mps (Apple GPU), "
                                                       "cpu or cuda; falls back to cpu if it fails")
    ap.add_argument("--arousal-backend", choices=["audeering", "odyssey"], default=None,
                    help="speech-emotion model for the voice channel (default: saved_models/prosody_arousal's)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--raw", dest="baseline", action="store_false", default=None,
                      help="voice channel in raw mode (fixed cutoffs, no rider baseline)")
    mode.add_argument("--baseline", dest="baseline", action="store_true", default=None,
                      help="voice channel in baseline mode (the default)")
    ap.add_argument("--override-log", type=Path,
                    help="append, as labels (JSONL), each question counted while the passenger has pinned a "
                         "state ('keep this for my next questions'); one-off corrections stay in the page")
    args = ap.parse_args(argv)

    speech = None if args.no_speech else SpeechService(args.asr_model, args.asr_device, args.arousal_backend,
                                                       args.baseline)
    handler = build(args.text_model, speech, args.override_log, args.baseline, args.arousal_backend)
    if speech:
        threading.Thread(target=speech.load, args=(handler.model_lock,), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Text model: {handler.estimator.text_model_name}", flush=True)
    print(f"Mock D with real emotion: {url}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
