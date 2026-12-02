"""tools/asr_roundtrip.py and tools/train_asr_robust.py: the parts that need no TTS, recogniser or training."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EC_DIR = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, EC_DIR / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rt = load_tool("asr_roundtrip")
tr = load_tool("train_asr_robust")


def kate_split():
    df = pd.read_csv(EC_DIR / "av_passenger_questions_2000.csv")
    train = df.sample(frac=0.8, random_state=42)
    return train, df.drop(train.index)


def test_split_table_is_kates_split():
    rows = rt.split_table()
    train, test = kate_split()
    assert {r["row"] for r in rows if r["split"] == "test"} == set(test.index)
    assert {r["row"] for r in rows if r["split"] == "train"} == set(train.index)
    assert len({r["id"] for r in rows}) == len(rows) == 2000


def test_mix_is_deterministic_and_hits_the_snr():
    speech = np.sin(np.linspace(0, 2000, 32000)).astype(np.float32) * 0.1
    assert rt.mix(speech, None, 1) is speech
    a, b = rt.mix(speech, 10.0, 7), rt.mix(speech, 10.0, 7)
    np.testing.assert_array_equal(a, b)
    noise = a - speech
    assert 10 * np.log10(np.mean(speech ** 2) / np.mean(noise ** 2)) == pytest.approx(10.0, abs=0.5)


@pytest.mark.parametrize("text, expected", [
    ("i'm sure we're fine", "i am sure we are fine"),
    ("i am sure we are fine", "i'm sure we're fine"),
    ("why did we stop", "why did we stop"),
])
def test_toggle_contractions(text, expected):
    assert tr.toggle_contractions(text) == expected


@pytest.mark.parametrize("seed", [42, 1])
def test_training_seed_does_not_move_the_split(monkeypatch, seed):
    monkeypatch.setattr(tr, "SEED", seed)
    train_df, test_df = tr.load_split()
    train, test = kate_split()
    assert set(test_df.index) == set(test.index) and set(train_df.index) == set(train.index)


def test_training_texts_use_only_training_transcripts_of_one_recogniser():
    train_df, test_df = tr.load_split()
    row = int(train_df.index[0])
    test_row = int(test_df.index[0])
    transcripts = [
        {"split": "train", "asr": "base.en", "row": row, "hyp": "A completely different wording?"},
        {"split": "train", "asr": "base.en", "row": row, "hyp": train_df.loc[row, "question"].upper()},  # same once normalised
        {"split": "train", "asr": "small.en", "row": row, "hyp": "from another recogniser"},
        {"split": "test", "asr": "base.en", "row": test_row, "hyp": "a test question must never be trained on"},
    ]
    pairs, sources = tr.training_texts(train_df, transcripts, "base.en")
    texts = {t for t, _ in pairs}
    assert "a completely different wording" in texts
    assert "from another recogniser" not in texts and "a test question must never be trained on" not in texts
    assert sources["typed"] == len(train_df) and sources["transcript"] == 1
    assert len(texts) == len(pairs)


def test_test_transcripts_must_come_from_the_test_split():
    _, test_df = tr.load_split()
    good = {"split": "test", "asr": "small.en", "row": int(test_df.index[0])}
    assert tr.test_transcripts(test_df, [good], "small.en") == [good]
    with pytest.raises(SystemExit):
        tr.test_transcripts(test_df, [good], "base.en")


def test_retraining_refuses_to_overwrite_kates_models(tmp_path):
    _, test_df = tr.load_split()
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"split": "test", "asr": "small.en", "row": int(test_df.index[0]),
                                "emotion": "calm", "cond": "clean", "hyp": "hello"}) + "\n")
    with pytest.raises(SystemExit, match="Refusing"):
        tr.main(["--models", "bag_of_words", "--transcripts", str(path), "--suffix", ""])
