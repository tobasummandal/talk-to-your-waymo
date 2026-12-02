"""Backward-compatible additions to emotion_predictor.py: observation_names, load_observation_model,
normalize_spoken and the "text_normalization" predictor setting."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import constants
import emotion_predictor as ep

EC_DIR = Path(__file__).resolve().parents[1]
SAVED = EC_DIR / "saved_models"


def original_write_confusion_matrix(model_dir, y_true, y_pred, id_to_emotion):
    """write_confusion_matrix as of commit 143eb1c, verbatim."""
    class_ids = sorted(id_to_emotion)
    index = {c: k for k, c in enumerate(class_ids)}
    counts = [[0] * len(class_ids) for _ in class_ids]
    for t, p in zip(y_true, y_pred):
        counts[index[int(t)]][index[int(p)]] += 1
    p_pred_given_true = [[c / sum(row) if sum(row) else 0.0 for c in row] for row in counts]
    n = sum(map(sum, counts))
    data = {
        "emotions": [id_to_emotion[c] for c in class_ids],
        "rows": "true emotion",
        "columns": "predicted emotion",
        "n_test": n,
        "accuracy": sum(counts[k][k] for k in range(len(class_ids))) / n if n else 0.0,
        "counts": counts,
        "p_pred_given_true": p_pred_given_true,
    }
    path = Path(model_dir) / "confusion_matrix.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def test_default_confusion_matrix_file_is_byte_identical(tmp_path):
    rng = np.random.default_rng(0)
    y_true, y_pred = rng.integers(0, 4, 400), rng.integers(0, 4, 400)
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    original_write_confusion_matrix(tmp_path / "old", y_true, y_pred, constants.ID_TO_EMOTION)
    ep.write_confusion_matrix(tmp_path / "new", y_true, y_pred, constants.ID_TO_EMOTION)
    assert (tmp_path / "new" / "confusion_matrix.json").read_bytes() == (tmp_path / "old" / "confusion_matrix.json").read_bytes()


def test_observation_names_matrix(tmp_path):
    y_true = [0, 0, 1, 1, 1, 2, 3]
    y_pred = ["high", "high", "low", 0, "mid", "mid", 2]  # names or column indices
    path = ep.write_confusion_matrix(tmp_path, y_true, y_pred, constants.ID_TO_EMOTION,
                                     observation_names=["low", "mid", "high"], filename="audio.json",
                                     metadata={"status": "MEASURED"})
    data = json.loads(path.read_text())
    assert data["observations"] == ["low", "mid", "high"]
    assert data["counts"] == [[0, 0, 2], [2, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert "accuracy" not in data and data["status"] == "MEASURED"
    emotions, observations, B = ep.load_observation_model(path, smoothing=0)
    assert emotions == ["anxious", "calm", "curious", "confused"]
    assert observations == ["low", "mid", "high"]
    assert B[1].tolist() == pytest.approx([2 / 3, 1 / 3, 0])


@pytest.mark.parametrize("model", ["bag_of_words", "transformer_encoder", "gpt2"])
def test_load_observation_model_defaults_to_emotions(model):
    emotions, observations, B = ep.load_observation_model(SAVED / model)
    e2, B2 = ep.load_emission_matrix(SAVED / model)
    assert observations == emotions == e2
    assert np.array_equal(B, B2)


def test_missing_matrix_raises_model_not_available(tmp_path):
    with pytest.raises(ep.ModelNotAvailableError):
        ep.load_observation_model(tmp_path)


@pytest.mark.parametrize("text, expected", [
    ("I'm nervous about this. What if it stops?!", "i'm nervous about this what if it stops"),
    ("I’m nervous about this, what if it stops?", "i'm nervous about this what if it stops"),
    ("Why did we take the on-ramp so fast!!", "why did we take the on ramp so fast"),
    ("He said 'stop' -- then braked.", "he said stop then braked"),
    ("  Is   that\tnormal ? ", "is that normal"),
    ("", ""),
])
def test_normalize_spoken(text, expected):
    assert ep.normalize_spoken(text) == expected


def test_typed_and_whisper_punctuation_normalise_the_same():
    typed = "I thought we were fine back there. Why did you swerve a little at the last intersection?"
    heard = "I thought we were fine back there, why did you swerve a little at the last intersection?"
    assert ep.normalize_spoken(typed) == ep.normalize_spoken(heard)


def test_kate_models_do_not_normalise():
    p = ep.load_predictor(SAVED / "transformer_encoder")
    assert p.normalize is None


def test_text_normalization_setting(tmp_path):
    import shutil

    shutil.copytree(SAVED / "transformer_encoder", tmp_path / "m")
    cfg = json.loads((tmp_path / "m" / "predictor_config.json").read_text())
    cfg["text_normalization"] = "spoken"
    (tmp_path / "m" / "predictor_config.json").write_text(json.dumps(cfg))
    p = ep.load_predictor(tmp_path / "m")
    seen = []
    original = p._logits
    p._logits = lambda qs: (seen.extend(qs), original(qs))[1]
    p.predict("Are we OK?!")
    assert seen == ["are we ok"]
    cfg["text_normalization"] = "shouting"
    (tmp_path / "m" / "predictor_config.json").write_text(json.dumps(cfg))
    with pytest.raises(ep.ModelNotAvailableError):
        ep.load_predictor(tmp_path / "m")


@pytest.mark.parametrize("model", ["bag_of_words", "transformer_encoder"])
def test_saved_models_still_reproduce_their_confusion_matrix(model):
    """The notebooks' 'reload and check' path: the predictor through this file gives exactly the
    saved test-set confusion counts."""
    df = pd.read_csv(EC_DIR / "av_passenger_questions_2000.csv")
    test_df = df.drop(df.sample(frac=0.8, random_state=42).index)
    p = ep.load_predictor(SAVED / model)
    pred = p.predict(test_df["question"].tolist())
    counts = np.zeros((4, 4), dtype=int)
    for t, y in zip(test_df["emotion"], pred):
        counts[constants.EMOTION_TO_ID[t], constants.EMOTION_TO_ID[y]] += 1
    saved = json.loads((SAVED / model / "confusion_matrix.json").read_text())
    assert counts.tolist() == saved["counts"]
