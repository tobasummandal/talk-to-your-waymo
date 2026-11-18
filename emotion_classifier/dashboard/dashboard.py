"""Local web dashboard that compares the three saved emotion classifiers side by side.

Run it with the cpai environment (from the project folder or from inside dashboard/):

    python dashboard/dashboard.py

It loads the models from the project's saved_models/ (run the "Save model" section of each notebook first),
then opens http://127.0.0.1:8000 in your browser. Press Ctrl+C in the terminal to stop it.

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

from emotion_predictor import load_predictor  # noqa: E402  (needs PROJECT_ROOT on sys.path first)

DATA_CSV = PROJECT_ROOT / "av_passenger_questions_2000.csv"
SAVED_MODELS = PROJECT_ROOT / "saved_models"
PAGE = HERE / "dashboard.html"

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
    predictors = {}
    for m in MODELS:
        path = SAVED_MODELS / m["key"]
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run the 'Save model' section of that model's notebook first.")
        print(f"Loading {m['name']} from {path} ...", flush=True)
        predictors[m["key"]] = load_predictor(path)

    df = pd.read_csv(DATA_CSV)
    train_df = df.sample(frac=TRAIN_PERCENTAGE, random_state=SEED)
    test_df = df.drop(train_df.index)
    test_questions = test_df[["question", "emotion"]].to_dict("records")
    return predictors, test_questions


class DashboardHandler(BaseHTTPRequestHandler):
    predictors = {}
    test_questions = []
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
        elif self.path == "/api/random":
            self._send_json(200, random.choice(self.test_questions))
        elif self.path == "/api/models":
            self._send_json(200, MODELS)
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/predict":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            question = json.loads(self.rfile.read(length) or b"{}").get("question", "")
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be JSON with a 'question' field."})
            return

        question = str(question).strip()[:MAX_QUESTION_LENGTH]
        if not question:
            self._send_json(400, {"error": "Please type a question."})
            return

        results = []
        with self.model_lock:
            for m in MODELS:
                start = time.perf_counter()
                probabilities = self.predictors[m["key"]].predict_proba(question)
                elapsed_ms = (time.perf_counter() - start) * 1000
                results.append({
                    **m,
                    "emotion": max(probabilities, key=probabilities.get),
                    "probabilities": probabilities,
                    "ms": round(elapsed_ms, 1),
                })
        self._send_json(200, {"question": question, "results": results})

    def log_message(self, format, *args):
        pass  # keep the terminal quiet


def main():
    parser = argparse.ArgumentParser(description="Emotion classifier comparison dashboard")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    args = parser.parse_args()

    DashboardHandler.predictors, DashboardHandler.test_questions = load_everything()

    # 127.0.0.1 = only reachable from this computer
    server = ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nDashboard running at {url}  (Ctrl+C to stop)", flush=True)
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
