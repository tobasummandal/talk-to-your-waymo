"""Temperature scaling for the emotion classifiers: make their confidence match how often they are right.

A fine-tuned classifier is typically far too sure of itself: Kate's GPT-2 is still ~98% sure when it is
wrong, so the HMM cannot smooth its mistakes. Temperature scaling divides the logits by one number T
(> 1 softens) before the softmax, fitted to minimise log loss on questions the model was not trained
on. The winning label never changes, so accuracy is unchanged; only the confidence does.

The only questions none of the models were trained on are the two test sets (Kate's 400 with cues, the
plain set's held-out frames without cues). So the measurement is cross-fitted: each test set is split
in two folds (Kate's at random, the plain set by question frame, so no wording is in both), T is fitted
on one fold of both sets together and measured on the other fold, then the other way round. Every
number reported below is measured on questions that did not choose its T.

Then T is fitted once more on all the test questions and saved as temperature.json in each model's
folder, for use. That final T has seen the test sets: judge it on new questions, not on these.

Models: saved_models/gpt2_plain (the system's classifier, tools/train_gpt2_plain.py) and gpt2 (Kate's
original, for comparison). The HMM uses the saved T for typed questions (README, "Typed questions:
calibrated probabilities"). Run from emotion_classifier/:

    python tools/calibrate_temperature.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

EC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EC_DIR))
sys.path.insert(0, str(EC_DIR / "tools"))
import constants  # noqa: E402
import emotion_predictor  # noqa: E402
import train_gpt2_plain as common  # noqa: E402

SAVED = EC_DIR / "saved_models"
MODELS = {"gpt2 (Kate's)": SAVED / "gpt2", "gpt2_plain": SAVED / "gpt2_plain"}
EMOS = [constants.ID_TO_EMOTION[i] for i in sorted(constants.ID_TO_EMOTION)]
SEED = 42


def logits_fn(model_dir: Path):
    """questions -> (n, 4) logits, columns in EMOS order."""
    p = emotion_predictor.load_predictor(model_dir)
    return lambda qs: p._logits(p._prepared(qs)).cpu()


def all_logits(f, questions):
    out = []
    for i in range(0, len(questions), 32):
        with torch.no_grad():
            out.append(f(questions[i:i + 32]))
    return torch.cat(out).double()


def fit_t(logits: torch.Tensor, y: torch.Tensor) -> float:
    """The T in [0.05, 100] that minimises log loss (searched on a log grid, then refined)."""
    nll = lambda t: float(torch.nn.functional.cross_entropy(logits / t, y))  # noqa: E731
    grid = np.exp(np.linspace(np.log(0.05), np.log(100), 400))
    best = min(grid, key=nll)
    fine = np.exp(np.linspace(np.log(best) - 0.05, np.log(best) + 0.05, 200))
    return float(min(fine, key=nll))


def metrics(logits, y, t=1.0):
    p = torch.softmax(logits / t, -1)
    conf, pred = p.max(-1)
    right = pred == y
    bins = torch.clamp((conf * 10).long(), max=9)
    ece = sum(float((bins == b).float().mean()) * abs(float(right[bins == b].float().mean()) - float(conf[bins == b].mean()))
              for b in range(10) if (bins == b).any())
    return {"accuracy": round(float(right.float().mean()), 4),
            "log_loss": round(float(torch.nn.functional.cross_entropy(logits / t, y)), 4),
            "ece": round(ece, 4),
            "mean_confidence": round(float(conf.mean()), 4),
            "median_confidence_when_wrong": round(float(conf[~right].median()), 4) if (~right).any() else None,
            "share_at_least_99pct_sure": round(float((conf >= 0.99).float().mean()), 4)}


def folds():
    _, test, _, plain = common.data()
    rng = np.random.default_rng(SEED)
    kate_fold = rng.permutation(len(test)) % 2
    frames = sorted(plain.frame.unique())
    rng.shuffle(frames)
    frame_fold = {f: i % 2 for i, f in enumerate(frames)}
    return {"with_cues": (test.question.tolist(), test.emotion.tolist(), kate_fold),
            "without_cues": (plain.question.tolist(), plain.emotion.tolist(), np.array([frame_fold[f] for f in plain.frame]))}


def main() -> int:
    sets = folds()
    report = {"made": time.strftime("%Y-%m-%d"), "method": __doc__.split("\n\n")[2].replace("\n", " "), "models": {}}
    for name, d in MODELS.items():
        f = logits_fn(d)
        L = {k: all_logits(f, qs) for k, (qs, _, _) in sets.items()}
        Y = {k: torch.tensor([EMOS.index(e) for e in ys]) for k, (_, ys, _) in sets.items()}
        F = {k: torch.tensor(fo) for k, (_, _, fo) in sets.items()}
        before = {k: [] for k in sets}
        after = {k: [] for k in sets}
        ts = []
        for fold in (0, 1):
            fit_l = torch.cat([L[k][F[k] == fold] for k in sets])
            fit_y = torch.cat([Y[k][F[k] == fold] for k in sets])
            t = fit_t(fit_l, fit_y)
            ts.append(round(t, 3))
            for k in sets:
                m = F[k] != fold
                before[k].append((L[k][m], Y[k][m]))
                after[k].append((L[k][m], Y[k][m], t))
        res = {"t_per_fold": ts}
        for k in sets:
            # pool the two held-out folds, each scaled with the T fitted on the other fold
            lb = torch.cat([l for l, _ in before[k]]); yb = torch.cat([y for _, y in before[k]])  # noqa: E702
            la = torch.cat([l / t for l, _, t in after[k]])
            res[k] = {"before": metrics(lb, yb), "after (cross-fitted T)": metrics(la, yb)}
        t_all = fit_t(torch.cat(list(L.values())), torch.cat(list(Y.values())))
        res["t_saved"] = round(t_all, 3)
        (d / "temperature.json").write_text(json.dumps(
            {"temperature": round(t_all, 4), "fitted_on": "Kate's 400 test questions + the plain set's test rows",
             "made": report["made"], "by": "tools/calibrate_temperature.py",
             "use": "divide the logits by this before the softmax"}, indent=1), encoding="utf-8")
        report["models"][name] = res
        print(name, json.dumps(res, indent=1), flush=True)
    (SAVED / "temperature_calibration.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
