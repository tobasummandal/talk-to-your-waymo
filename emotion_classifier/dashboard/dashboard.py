"""Local web dashboard that compares the saved emotion classifiers side by side.

A second page, http://127.0.0.1:8000/hmm, runs a long conversation through one classifier and the
HMM in hmm.py, and plots what the HMM believes about the passenger's emotion after every question.
Questions can also be spoken there (record in the page or upload an audio file): the speech front end
in speech/ transcribes them and adds the voice's arousal as a second HMM channel. The speech models
load in the background when the dashboard starts (the first run downloads them, about 1.1 GB); pass
--no-speech to skip them.

Run it with the cpai environment (from the project folder or from inside dashboard/):

    python dashboard/dashboard.py

It loads the models from the project's saved_models/ (run the "Save model" section of each notebook first),
skipping any that aren't there yet (e.g. GPT-2, whose weights aren't in git), then opens http://127.0.0.1:8000 in your browser. Press Ctrl+C in the terminal to stop it.

Uses only Python's built-in web server. Speech input needs the packages in requirements-speech.txt;
without them the page works as before and says that speech is unavailable.
"""

import argparse
import base64
import binascii
import json
import random
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent          # dashboard/
PROJECT_ROOT = HERE.parent                      # where the data, saved_models/ and emotion_predictor.py live
sys.path.insert(0, str(PROJECT_ROOT))

from emotion_predictor import ModelNotAvailableError, at_temperature, load_predictor, load_temperature  # noqa: E402  (needs PROJECT_ROOT on sys.path first)
import hmm_parameters  # noqa: E402
from hmm import HMM  # noqa: E402

DATA_CSV = PROJECT_ROOT / "av_passenger_questions_2000.csv"
SAVED_MODELS = PROJECT_ROOT / "saved_models"
PAGE = HERE / "dashboard.html"
HMM_PAGE = HERE / "hmm.html"

# Same split as the notebooks, so "random question" only draws from questions no model trained on
TRAIN_PERCENTAGE = 0.8
SEED = 42

MODELS = [
    {"key": "bag_of_words", "name": "Bag of Words", "detail": "TF-IDF features + small neural network"},
    {"key": "transformer_encoder", "name": "Transformer Encoder", "detail": "Encoder trained from scratch on this dataset"},
    {"key": "gpt2", "name": "Fine-tuned GPT-2 (Kate's original)", "detail": "Pretrained GPT-2 (124M) fine-tuned on this dataset"},
    {"key": "bag_of_words_asr", "name": "Bag of Words (ASR-robust)", "detail": "Bag of Words retrained on typed and transcribed questions"},
    {"key": "transformer_encoder_asr", "name": "Transformer Encoder (ASR-robust)", "detail": "Transformer Encoder retrained on typed and transcribed questions"},
    # The system's classifier (tools/train_gpt2_plain.py; weights from the Box data bundle). "calibrated"
    # applies the folder's temperature.json (tools/calibrate_temperature.py) to the probabilities shown on
    # the compare page; the HMM page and the rest of the system use it for every model that has one.
    # An entry may also name "dir", its folder under saved_models/ when that differs from the key.
    {"key": "gpt2_plain", "calibrated": True,
     "name": "GPT-2 + plain questions, calibrated (the system's)",
     "detail": "GPT-2 retrained on this dataset plus questions without helper cues, probabilities temperature-scaled"},
]


def model_dir(key):
    """A model's folder under saved_models/ (its key, unless its MODELS entry names a "dir")."""
    m = next((m for m in MODELS if m["key"] == key), {})
    return SAVED_MODELS / m.get("dir", key)

MAX_QUESTION_LENGTH = 1000
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # a few minutes of WAV; a push-to-talk question is far smaller
MAX_BODY_BYTES = MAX_AUDIO_BYTES * 4 // 3 + 1024 * 1024  # base64 overhead plus the conversation history


class SpeechService:
    """The speech front end (speech/), loaded once in a background thread so the page stays usable.

    state: "off" (--no-speech), "loading", "ready" or "error" (with the reason, e.g. a missing package).
    """

    def __init__(self, asr_model, arousal_backend, baseline):
        self.options = {"asr_model": asr_model, "arousal_backend": arousal_backend, "baseline": baseline}
        self.state, self.error, self.pipeline = "loading", None, None

    def load(self):
        try:
            from speech.pipeline import SpeechPipeline

            print("Loading speech models (first run downloads them) ...", flush=True)
            self.pipeline = SpeechPipeline(asr_model=self.options["asr_model"],
                                           arousal_backend=self.options["arousal_backend"],
                                           baseline=self.options["baseline"])
            self.state = "ready"
            print("Speech input ready.", flush=True)
        except Exception as e:  # missing package, no network for the first download, ...
            self.state, self.error = "error", f"{type(e).__name__}: {e}"
            print(f"  Speech input SKIPPED: {self.error}", flush=True)

    def info(self):
        out = {"state": self.state, "error": self.error, **self.options}
        if self.pipeline is not None and self.pipeline.prosody is not None:
            pro = self.pipeline.prosody
            out.update({"arousal_backend": pro.backend_name, "mode": pro.mode,
                        "sensor_file": pro.sensor_file.name})
        return out


def load_everything():
    """Load every model that's available. A missing model is skipped with a warning (not a crash), so the
    dashboard still works on a fresh clone without the GPT-2 weights. Returns (predictors, missing, test_questions)."""
    predictors, missing = {}, []
    for m in MODELS:
        path = model_dir(m["key"])
        print(f"Loading {m['name']} from {path} ...", flush=True)
        try:
            predictors[m["key"]] = load_predictor(path)
            if m.get("calibrated"):
                predictors[m["key"]].temperature = load_temperature(path)
                print(f"  temperature {predictors[m['key']].temperature:.2f}", flush=True)
        except ModelNotAvailableError as e:
            print(f"  SKIPPED: {e}", flush=True)
            missing.append({**m, "reason": str(e)})
    if not predictors:
        raise SystemExit("No models could be loaded, so there is nothing to show. See the messages above.")

    df = pd.read_csv(DATA_CSV)
    train_df = df.sample(frac=TRAIN_PERCENTAGE, random_state=SEED)
    test_df = df.drop(train_df.index)
    test_questions = test_df[["question", "emotion"]].to_dict("records")
    return predictors, missing, test_questions


def load_hmms(predictors):
    """One HMM per loaded classifier, using that classifier's confusion matrix as the sensor model.

    Returns (hmms, problems): a classifier without confusion_matrix.json, or an incomplete
    hmm_parameters.py, is left out with the reason in problems, and the HMM page shows it.
    """
    hmms, problems = {}, []
    for m in MODELS:
        if m["key"] not in predictors:
            continue
        try:
            hmms[m["key"]] = HMM(model_dir(m["key"]))
        except (ModelNotAvailableError, ValueError) as e:
            print(f"  HMM for {m['name']} SKIPPED: {e}", flush=True)
            problems.append({**m, "reason": str(e)})
    return hmms, problems


class DashboardHandler(BaseHTTPRequestHandler):
    predictors = {}
    missing = []        # models that couldn't be loaded, with the reason; shown as a note on the page
    test_questions = []
    hmms = {}           # model key -> HMM whose sensor model is that classifier's confusion matrix
    hmm_problems = []   # classifiers the HMM page can't use, with the reason
    speech = None       # SpeechService, or None with --no-speech
    estimators = {}     # model key -> speech.estimator.EmotionEstimator (text + speech_text + audio channels)
    model_lock = threading.Lock()  # run one prediction at a time; PyTorch models aren't meant to be shared across threads

    def _send(self, status, body, content_type):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status, payload):
        self._send(status, json.dumps(payload), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_text(encoding="utf-8"), "text/html; charset=utf-8")
        elif self.path in ("/hmm", "/hmm.html"):
            self._send(200, HMM_PAGE.read_text(encoding="utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/hmm/info":
            self._send_json(200, self._hmm_info())
        elif self.path == "/api/speech/info":
            self._send_json(200, self.speech.info() if self.speech else {"state": "off", "error": None})
        elif self.path == "/api/random":
            self._send_json(200, random.choice(self.test_questions))
        elif self.path == "/api/models":
            self._send_json(200, {"models": self._available(), "missing": self.missing})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        handlers = {"/api/predict": self._predict, "/api/explain": self._explain}
        if self.path not in handlers and self.path not in ("/api/hmm/step", "/api/speech/step"):
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "Request too large."})
                return
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be JSON with a 'question' field."})
            return

        if self.path == "/api/speech/step":  # a spoken question: audio instead of a 'question' field
            self._speech_step(body)
            return

        question = str(body.get("question", "")).strip()[:MAX_QUESTION_LENGTH]
        if not question:
            self._send_json(400, {"error": "Please type a question."})
            return
        if self.path == "/api/hmm/step":
            self._hmm_step(question, body)
        else:
            handlers[self.path](question)

    def _available(self):
        return [m for m in MODELS if m["key"] in self.predictors]

    def _explain(self, question):
        """SHAP word contributions for every model. Separate from /api/predict because it is slower
        (hundreds of model calls per question), so the page shows predictions first and fills this in after."""
        results = []
        with self.model_lock:
            for m in self._available():
                start = time.perf_counter()
                try:
                    exp = self.predictors[m["key"]].explain(question)[0]
                    # NaN would be written as a bare NaN, which isn't JSON: the page couldn't read the
                    # response at all, so every model's explanation would fail. Report it for this model only.
                    if not (np.isfinite(exp.values).all() and np.isfinite(exp.base_values).all()):
                        raise ValueError("the model returned NaN for some words")
                except Exception as e:  # one model failing shouldn't blank out the others
                    results.append({"key": m["key"], "error": f"{type(e).__name__}: {e}"})
                    continue
                elapsed_ms = (time.perf_counter() - start) * 1000
                emotions = list(exp.output_names)
                results.append({
                    "key": m["key"],
                    "tokens": [str(t) for t in exp.data],  # include trailing spaces, so joining rebuilds the question
                    # probability of each emotion with every word removed; base + sum(values) = model's probability
                    "base": {e: float(exp.base_values[i]) for i, e in enumerate(emotions)},
                    "values": {e: exp.values[:, i].astype(float).tolist() for i, e in enumerate(emotions)},
                    "ms": round(elapsed_ms, 1),
                })
        self._send_json(200, {"question": question, "results": results})

    def _predict(self, question):
        results = []
        with self.model_lock:
            for m in self._available():
                start = time.perf_counter()
                try:
                    probabilities = self.predictors[m["key"]].predict_proba(question)
                except Exception as e:  # one model failing shouldn't blank out the others
                    results.append({**m, "error": f"{type(e).__name__}: {e}"})
                    continue
                elapsed_ms = (time.perf_counter() - start) * 1000
                results.append({
                    **m,
                    "emotion": max(probabilities, key=probabilities.get),
                    "probabilities": probabilities,
                    "ms": round(elapsed_ms, 1),
                })
        self._send_json(200, {"question": question, "results": results})

    # ---------------------------------------------------------------- HMM page

    def _hmm_info(self):
        """The classifiers the HMM page can use, and the HMM's parameters for each (shown on the page)."""
        models = []
        for m in self._available():
            if m["key"] not in self.hmms:
                continue
            entry = {**m, "emission": self.hmms[m["key"]].emission_matrix,
                     "text_evidence": "probabilities" if (model_dir(m["key"]) / "temperature.json").exists() else "label",
                     "temperature": load_temperature(model_dir(m["key"]))}
            est = self._estimator(m["key"])
            if est is not None:
                entry["speech_text_emission"] = est.hmm.sensor_models["speech_text"]
                entry["speech_text_sensor"] = est.speech_text_sensor
            models.append(entry)
        audio = None
        est = next((self._estimator(m["key"]) for m in models), None)
        if est is not None:
            audio = {"emission": est.hmm.sensor_models["audio"], "observations": est.hmm.observation_names["audio"],
                     "status": est.audio_sensor_status, "file": est.audio_sensor.name}
        return {
            "emotions": hmm_parameters._emotions(),
            "transitions": hmm_parameters.TRANSITIONS,
            "initial": hmm_parameters.INITIAL,
            "models": models,
            "missing": self.missing + self.hmm_problems,
            "audio_sensor": audio,
            "speech": self.speech.info() if self.speech else {"state": "off", "error": None},
        }

    def _estimator(self, key):
        """The multi-channel estimator for one classifier (built on first use; None if it can't be)."""
        if key not in self.estimators:
            try:
                from speech.estimator import EmotionEstimator

                sensor = None
                if self.speech and self.speech.pipeline and self.speech.pipeline.prosody:
                    sensor = self.speech.pipeline.prosody.sensor_file
                elif self.speech:
                    from speech.estimator import default_audio_sensor

                    sensor = default_audio_sensor(baseline=self.speech.options["baseline"],
                                                  backend=self.speech.options["arousal_backend"])
                self.estimators[key] = EmotionEstimator(model_dir(key), predictor=self.predictors[key],
                                                        audio_sensor=sensor)
            except Exception as e:  # e.g. the audio sensor matrix is missing
                print(f"  multi-channel HMM for {key} unavailable: {e}", flush=True)
                self.estimators[key] = None
        return self.estimators[key]

    @staticmethod
    def _history(observations):
        """The page's conversation as estimator history: a label (typed, the original format) or
        {"observations": {...}, "weights": {...}} per earlier question."""
        history = []
        for o in observations:
            if isinstance(o, str):
                history.append({"observations": {"text": o}, "weights": {}})
            elif isinstance(o, dict) and isinstance(o.get("observations"), dict):
                weights = o.get("weights") or {}
                if not isinstance(weights, dict):
                    raise ValueError("'weights' must be an object")
                history.append({"observations": o["observations"], "weights": weights})
            else:
                raise ValueError("Each earlier observation must be an emotion or {observations, weights}.")
        return history

    def _typed_evidence(self, key, question):
        """(observation, probabilities shown) for a typed question, as speech.estimator.EmotionEstimator
        makes them: the probabilities at the model's saved temperature, and those probabilities as the
        observation (soft evidence), or the label if the model has no temperature.json."""
        path = model_dir(key)
        predictor = self.predictors[key]
        probs = at_temperature(predictor.predict_proba(question), load_temperature(path),
                               applied=getattr(predictor, "temperature", 1.0))
        if (path / "temperature.json").exists():
            return probs, probs
        return max(probs, key=probs.get), probs

    def _hmm_step(self, question, body):
        """Classify one more question of the conversation and return the HMM's updated belief.

        The page keeps the conversation and sends each earlier question's observations back in
        `observations`; the server replays them through a freshly reset HMM and adds this question's.
        That keeps the server stateless, so a reload, a second tab or a model switch can't leave a
        stale HMM behind. A conversation of typed questions only runs on the text-only HMM; one with
        a spoken question goes to the multi-channel estimator (_hmm_step_multi).
        """
        key = body.get("model")
        observations = body.get("observations", [])
        if key not in self.hmms:
            self._send_json(400, {"error": f"No HMM for model {key!r}."})
            return
        if not isinstance(observations, list):
            self._send_json(400, {"error": "'observations' must be a list of emotions."})
            return

        typed_only = all(isinstance(o, str) or (isinstance(o, dict) and isinstance(o.get("observations"), dict)
                                                and set(o["observations"]) <= {"text"}) for o in observations)
        if not typed_only:
            self._hmm_step_multi(question, key, observations)
            return
        hmm = self.hmms[key]
        with self.model_lock:
            try:
                hmm.reset()
                for h in self._history(observations):
                    hmm.update_multi(h["observations"], h["weights"])
                # What the HMM expected before hearing this question: INITIAL for the first question,
                # otherwise the last belief pushed one step through the transition probabilities.
                before = hmm.prior()
                obs, probabilities = self._typed_evidence(key, question)
                hmm.update(obs)
            except ValueError as e:  # e.g. an observation that isn't one of the four emotions
                self._send_json(400, {"error": str(e)})
                return
            result = {
                "question": question,
                "prediction": max(probabilities, key=probabilities.get),
                "probabilities": probabilities,
                "evidence": "probabilities" if isinstance(obs, dict) else "label",
                "obs": {"observations": {"text": obs}, "weights": {}},
                "prior": before,
                "belief": hmm.get_current_distribution(),
                "most_likely": hmm.most_likely_emotion(),
            }
        self._send_json(200, result)

    def _hmm_step_multi(self, question, key, observations):
        """A typed question in a conversation that already has spoken questions: replay every earlier
        question on its own channels, then add this one on the text channel."""
        est = self._estimator(key)
        if est is None:
            self._send_json(400, {"error": f"No multi-channel HMM for model {key!r}."})
            return
        with self.model_lock:
            try:
                est.restore(self._history(observations))
                r = est.observe_text(question)
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
        self._send_json(200, self._turn_json(r, question=question))

    @staticmethod
    def _turn_json(r, **extra):
        text = r["channels"]["text"]
        return {
            "prediction": text["label"],
            "probabilities": text["probabilities"],
            "evidence": text.get("evidence"),
            "prior": r["prior"],
            "belief": r["belief"],
            "most_likely": r["most_likely"],
            "style": r["style"],
            "expected_costs": r["expected_costs"],
            "reason": r["reason"],
            "incongruent": r["incongruent"],
            "channels": r["channels"],
            "obs": {"observations": r["observations"], "weights": r["weights"]},
            "needs_confirmation": r["needs_confirmation"],
            **extra,
        }

    def _speech_step(self, body):
        """A spoken question: decode the audio, transcribe it and measure the voice's arousal, then
        fuse both channels with the earlier questions (replayed, as in _hmm_step) in the HMM.

        Body: {"audio_b64": <any audio file, base64>, "model": <classifier key>, "observations": [...earlier
        questions, as for /api/hmm/step...], "passenger": <id>, "baseline_arousal": [...] (baseline
        mode, the default: arousal of this passenger's earlier usable questions, oldest first)}.
        The audio is decoded and processed in memory and never written to disk.
        """
        if not self.speech or self.speech.state != "ready":
            state = self.speech.state if self.speech else "off"
            reason = (self.speech.error if self.speech else None) or {
                "loading": "Speech models are still loading; try again in a moment.",
                "off": "The dashboard was started with --no-speech."}.get(state, "Speech input is unavailable.")
            self._send_json(503, {"error": reason, "state": state})
            return
        key = body.get("model")
        observations = body.get("observations", [])
        if key not in self.hmms:
            self._send_json(400, {"error": f"No HMM for model {key!r}."})
            return
        if not isinstance(observations, list):
            self._send_json(400, {"error": "'observations' must be a list."})
            return
        try:
            audio_bytes = base64.b64decode(str(body.get("audio_b64", "")), validate=True)
        except (binascii.Error, ValueError):
            self._send_json(400, {"error": "'audio_b64' must be base64-encoded audio."})
            return
        if not audio_bytes or len(audio_bytes) > MAX_AUDIO_BYTES:
            self._send_json(400, {"error": "Send one short recording (up to 25 MB)."})
            return
        passenger = str(body.get("passenger") or "passenger")[:64]
        baseline = body.get("baseline_arousal") or []
        est = self._estimator(key)
        if est is None:
            self._send_json(400, {"error": f"No multi-channel HMM for model {key!r}."})
            return

        from speech.audio import load_audio

        pipeline = self.speech.pipeline
        with self.model_lock:
            try:
                start = time.perf_counter()
                try:
                    pcm = load_audio(audio_bytes)
                except Exception as e:
                    raise ValueError(f"Couldn't read that as audio ({type(e).__name__}). "
                                     "Send a WAV, WebM, M4A, MP3, FLAC or OGG recording.") from e
                decode_ms = (time.perf_counter() - start) * 1000
                if len(pcm) < 1600:
                    raise ValueError("The recording is too short.")
                if pipeline.prosody is not None and pipeline.prosody.baseline_enabled:
                    n = pipeline.prosody.config["baseline_mode"]["baseline_turns"]
                    values = [float(v) for v in baseline if isinstance(v, (int, float))][:n]
                    pipeline.prosody.forget()
                    if values:
                        pipeline.prosody.load_baselines({passenger: {"arousal": values, "features": []}})
                est.restore(self._history(observations))
                turn = pipeline.process(pcm, passenger_id=passenger)
                r = est.observe_speech(turn)
                turn.timings_ms["decode"] = round(decode_ms, 1)
                turn.timings_ms["total"] = round((time.perf_counter() - start) * 1000, 1)
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            except Exception as e:  # undecodable upload and the like
                self._send_json(400, {"error": f"Couldn't process the audio: {type(e).__name__}: {e}"})
                return
        self._send_json(200, self._turn_json(
            r, question=turn.transcript, kind="voice", audio_s=round(len(pcm) / 16000, 2),
            words=turn.words, arousal=turn.arousal, arousal_usable=turn.arousal_bin is not None,
            timings_ms=turn.timings_ms, voice_mode=pipeline.prosody.mode if pipeline.prosody else None))

    def log_message(self, format, *args):
        pass  # keep the terminal quiet


def main():
    parser = argparse.ArgumentParser(description="Emotion classifier comparison dashboard")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    parser.add_argument("--no-speech", action="store_true", help="don't load the speech models (typed questions only)")
    parser.add_argument("--asr-model", default="small.en", help="faster-whisper size for spoken questions")
    parser.add_argument("--arousal-backend", choices=["audeering", "odyssey"], default=None,
                        help="speech-emotion model for the voice channel (default: saved_models/prosody_arousal's)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw", dest="baseline", action="store_false", default=None,
                      help="voice channel in raw mode: fixed cutoffs on the raw arousal score, no rider baseline")
    mode.add_argument("--baseline", dest="baseline", action="store_true", default=None,
                      help="voice channel in baseline mode (the default unless the config says otherwise): "
                           "compare each rider with their own first questions")
    args = parser.parse_args()

    DashboardHandler.predictors, DashboardHandler.missing, DashboardHandler.test_questions = load_everything()
    DashboardHandler.hmms, DashboardHandler.hmm_problems = load_hmms(DashboardHandler.predictors)
    if not args.no_speech:
        DashboardHandler.speech = SpeechService(args.asr_model, args.arousal_backend, args.baseline)
        threading.Thread(target=DashboardHandler.speech.load, daemon=True).start()

    # 127.0.0.1 = only reachable from this computer
    server = ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nDashboard running at {url}  (Ctrl+C to stop)", flush=True)
    print(f"Emotion-over-time HMM page: {url}/hmm", flush=True)
    if DashboardHandler.missing:
        print(f"Running without: {', '.join(m['name'] for m in DashboardHandler.missing)}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
