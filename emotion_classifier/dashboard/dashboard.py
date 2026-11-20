"""Local web dashboard that compares the three saved emotion classifiers side by side.

A second page, http://127.0.0.1:8000/hmm, runs a long conversation through one classifier and the
HMM in hmm.py, and plots what the HMM believes about the passenger's emotion after every question.

Run it with the cpai environment (from the project folder or from inside dashboard/):

    python dashboard/dashboard.py

It loads the models from the project's saved_models/ (run the "Save model" section of each notebook first),
skipping any that aren't there yet (e.g. GPT-2, whose weights aren't in git), then opens http://127.0.0.1:8000 in your browser. Press Ctrl+C in the terminal to stop it.

Uses only Python's built-in web server, so there is nothing extra to install.
"""

import argparse
import json
import random
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent          # dashboard/
PROJECT_ROOT = HERE.parent                      # where the data, saved_models/ and emotion_predictor.py live
sys.path.insert(0, str(PROJECT_ROOT))

from emotion_predictor import ModelNotAvailableError, load_predictor  # noqa: E402  (needs PROJECT_ROOT on sys.path first)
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
    {"key": "gpt2", "name": "Fine-tuned GPT-2", "detail": "Pretrained GPT-2 (124M) fine-tuned on this dataset"},
]

MAX_QUESTION_LENGTH = 1000


def load_everything():
    """Load every model that's available. A missing model is skipped with a warning (not a crash), so the
    dashboard still works on a fresh clone without the GPT-2 weights. Returns (predictors, missing, test_questions)."""
    predictors, missing = {}, []
    for m in MODELS:
        path = SAVED_MODELS / m["key"]
        print(f"Loading {m['name']} from {path} ...", flush=True)
        try:
            predictors[m["key"]] = load_predictor(path)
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
            hmms[m["key"]] = HMM(SAVED_MODELS / m["key"])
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
        elif self.path == "/api/random":
            self._send_json(200, random.choice(self.test_questions))
        elif self.path == "/api/models":
            self._send_json(200, {"models": self._available(), "missing": self.missing})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        handlers = {"/api/predict": self._predict, "/api/explain": self._explain}
        if self.path not in handlers and self.path != "/api/hmm/step":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be JSON with a 'question' field."})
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
        models = [
            {**m, "emission": self.hmms[m["key"]].emission_matrix}
            for m in self._available() if m["key"] in self.hmms
        ]
        return {
            "emotions": hmm_parameters._emotions(),
            "transitions": hmm_parameters.TRANSITIONS,
            "initial": hmm_parameters.INITIAL,
            "models": models,
            "missing": self.missing + self.hmm_problems,
        }

    def _hmm_step(self, question, body):
        """Classify one more question of the conversation and return the HMM's updated belief.

        The page keeps the conversation and sends the classifier's earlier predictions in
        `observations`; the server replays them through a freshly reset HMM and adds this question's.
        That keeps the server stateless, so a reload, a second tab or a model switch can't leave a
        stale HMM behind.
        """
        key = body.get("model")
        observations = body.get("observations", [])
        if key not in self.hmms:
            self._send_json(400, {"error": f"No HMM for model {key!r}."})
            return
        if not isinstance(observations, list):
            self._send_json(400, {"error": "'observations' must be a list of emotions."})
            return

        hmm = self.hmms[key]
        with self.model_lock:
            try:
                probabilities = self.predictors[key].predict_proba(question)
                prediction = max(probabilities, key=probabilities.get)
                hmm.reset()
                for obs in observations:
                    hmm.update(obs)
                # What the HMM expected before hearing this question: INITIAL for the first question,
                # otherwise the last belief pushed one step through the transition probabilities.
                before = hmm.get_current_distribution()
                if observations:
                    before = {
                        to: sum(before[frm] * hmm.transition_matrix[frm][to] for frm in hmm.emotions)
                        for to in hmm.emotions
                    }
                hmm.update(prediction)
            except ValueError as e:  # e.g. an observation that isn't one of the four emotions
                self._send_json(400, {"error": str(e)})
                return
            result = {
                "question": question,
                "prediction": prediction,
                "probabilities": probabilities,
                "prior": before,
                "belief": hmm.get_current_distribution(),
                "most_likely": hmm.most_likely_emotion(),
            }
        self._send_json(200, result)

    def log_message(self, format, *args):
        pass  # keep the terminal quiet


def main():
    parser = argparse.ArgumentParser(description="Emotion classifier comparison dashboard")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    args = parser.parse_args()

    DashboardHandler.predictors, DashboardHandler.missing, DashboardHandler.test_questions = load_everything()
    DashboardHandler.hmms, DashboardHandler.hmm_problems = load_hmms(DashboardHandler.predictors)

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
