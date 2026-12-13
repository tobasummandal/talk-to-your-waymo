"""HMM.update_multi and channels; update() must reproduce the original single-channel HMM exactly."""

import json
import random
from pathlib import Path

import pytest

import emotion_predictor
import hmm_parameters
from hmm import HMM

EC_DIR = Path(__file__).resolve().parents[1]
SAVED = EC_DIR / "saved_models"
# every saved emotion-classifier confusion matrix (4 x 4), including confusion_matrix_asr.json files
CLASSIFIER_MATRICES = sorted(
    p for p in SAVED.glob("*/confusion_matrix*.json")
    if "observations" not in json.loads(p.read_text())
)
AUDIO = Path(__file__).resolve().parent / "fixtures" / "prosody_arousal" / "confusion_matrix.json"  # frozen placeholder


def original_load_emission_matrix(path, smoothing=1.0):
    """emotion_predictor.load_emission_matrix as of commit 143eb1c, reading a given matrix file."""
    import numpy as np

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    counts = np.asarray(data["counts"], dtype=float) + smoothing
    return data["emotions"], counts / counts.sum(axis=1, keepdims=True)


class OriginalHMM:
    """hmm.py's HMM as of commit 143eb1c (before channels), verbatim apart from the class name and
    reading the matrix file it is given."""

    def __init__(self, matrix_path, smoothing=1.0):
        self.emotions = hmm_parameters._emotions()
        self.transition_matrix = hmm_parameters.TRANSITIONS
        self.initial_distribution = hmm_parameters.INITIAL
        emission_emotions, B = original_load_emission_matrix(matrix_path, smoothing)
        self.emission_matrix = {
            true: {pred: float(B[i, j]) for j, pred in enumerate(emission_emotions)}
            for i, true in enumerate(emission_emotions)
        }
        self.current_distribution = dict(self.initial_distribution)
        self.observations = []
        self.history = []

    def update(self, observation):
        if self.observations:
            prior = {emotion: 0.0 for emotion in self.emotions}
            for from_emotion in self.emotions:
                for to_emotion in self.emotions:
                    prior[to_emotion] += (
                        self.current_distribution[from_emotion] *
                        self.transition_matrix[from_emotion][to_emotion]
                    )
        else:
            prior = dict(self.current_distribution)
        updated_distribution = {
            emotion: prior[emotion] * self.emission_matrix[emotion][observation]
            for emotion in self.emotions
        }
        total = sum(updated_distribution.values())
        for emotion in self.emotions:
            updated_distribution[emotion] /= total
        self.observations.append(observation)
        self.current_distribution = updated_distribution
        self.history.append(dict(updated_distribution))


def test_there_are_matrices_to_check():
    names = {p.parent.name for p in CLASSIFIER_MATRICES}
    assert {"bag_of_words", "transformer_encoder", "gpt2"} <= names


@pytest.mark.parametrize("matrix", CLASSIFIER_MATRICES, ids=lambda p: f"{p.parent.name}/{p.name}")
@pytest.mark.parametrize("smoothing", [1.0, 0.5])
def test_update_reproduces_original_numbers_exactly(matrix, smoothing):
    # a model folder for confusion_matrix.json (the way every caller passes it), the file itself otherwise
    model_dir = matrix.parent if matrix.name == "confusion_matrix.json" else matrix
    emotions = hmm_parameters._emotions()
    rng = random.Random(f"{matrix}{smoothing}")
    for _ in range(20):
        sequence = [rng.choice(emotions) for _ in range(rng.randint(1, 25))]
        old = OriginalHMM(matrix, smoothing)
        new = HMM(model_dir, smoothing)
        assert new.emission_matrix == old.emission_matrix
        for obs in sequence:
            old.update(obs)
            new.update(obs)
            assert new.current_distribution == old.current_distribution  # exact float equality
        assert new.history == old.history
        assert new.observations == old.observations == sequence
        assert new.most_likely_emotion() == max(old.current_distribution, key=old.current_distribution.get)


def test_emission_matrix_is_still_the_text_channel():
    hmm = HMM(SAVED / "transformer_encoder")
    _, B = emotion_predictor.load_emission_matrix(SAVED / "transformer_encoder")
    assert hmm.emission_matrix["anxious"]["calm"] == float(B[0, 1])
    assert hmm.channels == ["text"]


def test_update_multi_text_only_equals_update():
    a, b = HMM(SAVED / "gpt2"), HMM(SAVED / "gpt2")
    for obs in ["calm", "anxious", "confused"]:
        a.update(obs)
        b.update_multi({"text": obs})
    assert a.history == b.history


def test_missing_channel_is_a_no_op():
    """A channel that abstains (None) leaves the update identical to text only (design doc 5.4)."""
    a = HMM(SAVED / "gpt2", channels={"audio": AUDIO})
    b = HMM(SAVED / "gpt2")
    a.update_multi({"text": "calm", "audio": None})
    b.update("calm")
    assert a.get_current_distribution() == b.get_current_distribution()
    assert a.channel_observations == [{"text": "calm", "audio": None}]


def test_fusion_matches_design_doc_example():
    """Design doc 5.4: GPT-2 text sensor + assumed audio sensor, calm words in a high-arousal voice."""
    hmm = HMM(SAVED / "gpt2", channels={"audio": AUDIO})
    text_only = HMM(SAVED / "gpt2")
    text_only.update("calm")
    belief = hmm.update_multi({"text": "calm", "audio": "high"})
    assert belief["anxious"] > 3 * text_only.get_current_distribution()["anxious"]
    assert max(belief, key=belief.get) == "calm"
    # the doc's numbers (anxious 0.15, calm 0.68), within 0.02: the placeholder is stored as
    # pseudo-counts out of 100, so add-one smoothing moves its probabilities slightly
    assert belief["anxious"] == pytest.approx(0.15, abs=0.02)
    assert belief["calm"] == pytest.approx(0.68, abs=0.02)


def test_weights_temper_a_channel():
    full = HMM(SAVED / "gpt2", channels={"audio": AUDIO})
    half = HMM(SAVED / "gpt2", channels={"audio": AUDIO})
    zero = HMM(SAVED / "gpt2", channels={"audio": AUDIO})
    text = HMM(SAVED / "gpt2")
    full.update_multi({"text": "calm", "audio": "high"})
    half.update_multi({"text": "calm", "audio": "high"}, weights={"audio": 0.5})
    zero.update_multi({"text": "calm", "audio": "high"}, weights={"audio": 0.0})
    text.update("calm")
    p = lambda h: h.get_current_distribution()["anxious"]  # noqa: E731
    assert p(text) < p(half) < p(full)
    assert p(zero) == pytest.approx(p(text), rel=1e-12)


def test_audio_only_channel_and_prior():
    hmm = HMM(channels={"audio": AUDIO})
    assert hmm.emission_matrix is None
    assert hmm.prior() == hmm_parameters.INITIAL
    hmm.update_multi({"audio": "high"})
    assert hmm.most_likely_emotion() == "anxious"
    prior = hmm.prior()
    assert sum(prior.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        hmm.update("calm")  # no text channel


@pytest.mark.parametrize("bad", [
    ({"text": "angry"}, None),
    ({"audio": "calm"}, None),
    ({"voice": "high"}, None),
    ({"text": "calm"}, {"text": -1}),
    ("calm", None),
])
def test_bad_observations_raise(bad):
    obs, weights = bad
    hmm = HMM(SAVED / "gpt2", channels={"audio": AUDIO})
    with pytest.raises(ValueError):
        hmm.update_multi(obs, weights)


def test_text_given_twice_is_an_error():
    with pytest.raises(ValueError):
        HMM(SAVED / "gpt2", channels={"text": SAVED / "bag_of_words"})
    with pytest.raises(ValueError):
        HMM()


def test_all_channels_absent_is_a_pure_prediction_step():
    hmm = HMM(SAVED / "gpt2")
    hmm.update("anxious")
    prior = hmm.prior()
    hmm.update_multi({"text": None})
    assert hmm.get_current_distribution() == pytest.approx(prior)
    assert hmm.observations == ["anxious", None]


# ---------------------------------------------------------------- probabilities as observations (soft evidence)
def test_probabilities_are_bayes_with_the_floor():
    hmm = HMM(SAVED / "gpt2")
    probs = {"anxious": 0.6, "calm": 0.0, "curious": 0.1, "confused": 0.3}
    prior = hmm.prior()
    belief = hmm.update(probs)
    expected = {e: prior[e] * max(probs[e], 0.01) for e in hmm.emotions}
    z = sum(expected.values())
    assert belief == pytest.approx({e: v / z for e, v in expected.items()})
    assert belief["calm"] > 0  # floored: one question never rules an emotion out


def test_a_borderline_question_moves_the_belief_less_than_a_clear_one():
    def after(second):
        hmm = HMM(SAVED / "gpt2")
        hmm.update({"anxious": 0.9, "calm": 0.04, "curious": 0.03, "confused": 0.03})
        return hmm.update(second)
    clear = after({"anxious": 0.02, "calm": 0.02, "curious": 0.02, "confused": 0.94})
    borderline = after({"anxious": 0.35, "calm": 0.05, "curious": 0.05, "confused": 0.55})
    assert clear["confused"] > borderline["confused"] and borderline["anxious"] > clear["anxious"]


@pytest.mark.parametrize("bad", [{"anxious": 1.0}, {"anxious": 0.5, "calm": 0.5, "curious": 0, "confused": "x"},
                                 {"anxious": 2, "calm": 0, "curious": 0, "confused": 0},
                                 {"anxious": 0, "calm": 0, "curious": 0, "confused": 0}])
def test_bad_probabilities_are_rejected(bad):
    with pytest.raises(ValueError):
        HMM(SAVED / "gpt2").update(bad)


def test_at_temperature_matches_dividing_the_logits():
    import torch

    z = torch.tensor([2.0, -1.0, 0.5, 4.0])
    emos = ["anxious", "calm", "curious", "confused"]
    p1 = dict(zip(emos, torch.softmax(z, -1).tolist()))
    p3 = dict(zip(emos, torch.softmax(z / 3.0, -1).tolist()))
    assert emotion_predictor.at_temperature(p1, 3.0) == pytest.approx(p3)
    assert emotion_predictor.at_temperature(p3, 3.0, applied=3.0) == pytest.approx(p3)
