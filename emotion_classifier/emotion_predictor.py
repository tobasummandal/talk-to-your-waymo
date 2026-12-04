"""Load a saved emotion classifier and predict the emotion behind a passenger question.

Each model notebook (bag_of_words, transformer_encoder, fine_tune_gpt) ends with a "Save model"
section that writes a folder under saved_models/. Any of those folders can be loaded here:

    from emotion_predictor import load_predictor

    predictor = load_predictor("saved_models/transformer_encoder")
    predictor.predict("Why did the car just slam on the brakes?")        # -> "anxious"
    predictor.predict_proba("Why did the car just slam on the brakes?")  # -> {"anxious": 0.91, ...}

predict() and predict_proba() also accept a list of questions and return a list.

The model classes below must match the ones in the notebooks (same layers, same names), because the
saved weights are loaded into them. Each notebook's save section reloads the model through this file
and checks that the predictions match, so a mismatch shows up there.
"""

import copy
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import shap

PREDICTOR_CONFIG = "predictor_config.json"
CONFUSION_MATRIX_FILE = "confusion_matrix.json"

# Which notebook regenerates each model, for error messages
_NOTEBOOKS = {
    "bag_of_words": "bag_of_words.ipynb",
    "transformer_encoder": "transformer_encoder.ipynb",
    "gpt2": "fine_tune_gpt.ipynb",
}


class ModelNotAvailableError(RuntimeError):
    """A saved model can't be loaded (missing folder, missing weights, or a missing library).

    The message says how to fix it. Callers that can carry on without that model (like the
    dashboard) catch this and skip it.
    """


class WeightsMismatchError(ModelNotAvailableError):
    """A model's weights file is not the one its folder pins in weights.sha256, so the confusion
    matrices saved next to it (the HMM's sensor models) were not measured on it."""


# A model folder may pin its weights: one "<sha256>  <file name>" line per file, as `shasum -a 256`
# writes it. GPT-2's weights are not in git (too large), so the pin is how a copy is checked.
WEIGHTS_PIN_FILE = "weights.sha256"


def _sha256(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pinned_weights(model_dir):
    """Check every file model_dir/weights.sha256 lists against its SHA-256 (about 0.3 s for GPT-2's
    500 MB). Raises WeightsMismatchError naming both hashes; does nothing if the folder pins nothing.
    Returns {file name: sha256} of the files checked."""
    model_dir = Path(model_dir)
    pin_path = model_dir / WEIGHTS_PIN_FILE
    if not pin_path.exists():
        return {}
    checked = {}
    for line in pin_path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        expected, name = line.split(maxsplit=1)
        name = name.lstrip("*").strip()
        path = model_dir / name
        if not path.exists():
            raise ModelNotAvailableError(f"{path} is missing; {pin_path} pins it (SHA-256 {expected}).")
        actual = _sha256(path)
        if actual != expected.lower():
            raise WeightsMismatchError(
                f"{path} is not the pinned file: its SHA-256 is {actual}, but {pin_path} expects {expected}. "
                f"The confusion matrices in {model_dir} were measured on the pinned weights, so this file "
                f"(a different or regenerated copy) would give the HMM the wrong sensor model. Get the "
                f"pinned file from the team (see README, 'GPT-2 weights'); after a deliberate retrain, "
                f"re-measure the confusion matrices and update {WEIGHTS_PIN_FILE}."
            )
        checked[name] = actual
    return checked


def _read_config(model_dir):
    path = Path(model_dir) / PREDICTOR_CONFIG
    if not path.exists():
        name = Path(model_dir).name
        notebook = _NOTEBOOKS.get(name, "that model's notebook")
        raise ModelNotAvailableError(
            f"No saved model at {model_dir} ({PREDICTOR_CONFIG} is missing). "
            f"Run the 'Save model' section of {notebook} first."
        )
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    # JSON object keys are always strings; turn the class IDs back into ints
    config["id_to_emotion"] = {int(k): v for k, v in config["id_to_emotion"].items()}
    return config


def write_config(model_dir, config):
    """Used by the notebooks to save the settings needed to rebuild a model."""
    with open(Path(model_dir) / PREDICTOR_CONFIG, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


# --------------------------------------------------------------------------------------------
# Confusion matrix -> sensor (emission) model for an HMM over the passenger's emotion
# --------------------------------------------------------------------------------------------

def write_confusion_matrix(model_dir, y_true, y_pred, id_to_emotion, observation_names=None,
                           filename=CONFUSION_MATRIX_FILE, metadata=None):
    """Used by the notebooks to save the test-set confusion matrix next to the model.

    Writes confusion_matrix.json with:
      emotions          class names in class-ID order (the row/column order of both matrices)
      counts            counts[i][j] = test questions whose true emotion is i and prediction is j
      p_pred_given_true each row of counts divided by its total: P(classifier says j | true emotion i),
                        the emission matrix of an HMM whose hidden state is the true emotion

    Optional, for sensor models that are not a 4-way emotion classifier (all default to the
    behaviour above, so the notebooks' files are unchanged):
      observation_names the column names when the sensor's outputs are not the emotions, e.g.
                        ["low", "mid", "high"] for the vocal-arousal channel. y_pred then holds
                        observation names or column indices, and the file gets an "observations"
                        field (rows stay the emotions, columns become these names).
      filename          write to another file in model_dir, e.g. "confusion_matrix_asr.json" for a
                        text sensor model measured on speech-recogniser transcripts.
      metadata          extra JSON fields saved alongside (how and on what the matrix was measured).
    """
    class_ids = sorted(id_to_emotion)
    index = {c: k for k, c in enumerate(class_ids)}
    if observation_names is None:
        columns = len(class_ids)
        column_of = lambda p: index[int(p)]  # noqa: E731
    else:
        observation_names = list(observation_names)
        columns = len(observation_names)
        column_of = lambda p: observation_names.index(p) if isinstance(p, str) else int(p)  # noqa: E731
    counts = [[0] * columns for _ in class_ids]
    for t, p in zip(y_true, y_pred):
        counts[index[int(t)]][column_of(p)] += 1

    p_pred_given_true = [
        [c / sum(row) if sum(row) else 0.0 for c in row] for row in counts
    ]
    n = sum(map(sum, counts))
    data = {
        "emotions": [id_to_emotion[c] for c in class_ids],
        "rows": "true emotion",
        "columns": "predicted emotion" if observation_names is None else "observation",
    }
    if observation_names is not None:
        data["observations"] = observation_names
    data["n_test"] = n
    if observation_names is None:
        data["accuracy"] = sum(counts[k][k] for k in range(len(class_ids))) / n if n else 0.0
    data["counts"] = counts
    data["p_pred_given_true"] = p_pred_given_true
    if metadata:
        data.update(metadata)
    path = Path(model_dir) / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def _sensor_file(model_dir, filename=None):
    """model_dir may be a model folder (read `filename`, default confusion_matrix.json) or a .json file."""
    path = Path(model_dir)
    if path.suffix == ".json":
        return path
    return path / (filename or CONFUSION_MATRIX_FILE)


def load_observation_model(model_dir, smoothing=1.0, filename=None):
    """Return (emotions, observations, B): B[i, j] = P(sensor reports observations[j] | true emotion i).

    The general form of load_emission_matrix, for any sensor whose confusion matrix was saved by
    write_confusion_matrix. `observations` is the file's "observations" field, or the emotions
    themselves for a classifier's matrix (every file the notebooks write), so for those this gives
    exactly load_emission_matrix's B. model_dir is a model folder (reads `filename`, default
    confusion_matrix.json) or the path of a matrix file, e.g. saved_models/x/confusion_matrix_asr.json.
    Smoothing works as in load_emission_matrix.
    """
    import numpy as np

    path = _sensor_file(model_dir, filename)
    if not path.exists():
        name = path.parent.name
        notebook = _NOTEBOOKS.get(name, "that model's notebook or script")
        raise ModelNotAvailableError(
            f"No confusion matrix at {path}. Run the 'Save model' section of {notebook} first."
        )
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    counts = np.asarray(data["counts"], dtype=float) + smoothing
    observations = data.get("observations", data["emotions"])
    return data["emotions"], observations, counts / counts.sum(axis=1, keepdims=True)


def load_emission_matrix(model_dir, smoothing=1.0):
    """Return (emotions, B) where B[i, j] = P(classifier predicts emotions[j] | true emotion is emotions[i]).

    Built from the saved test-set counts with add-`smoothing` (Laplace) smoothing, so no entry is
    exactly 0: with only ~100 test questions per emotion, a confusion that never showed up in the
    test set is unlikely, not impossible, and a 0 would let one observation rule a state out forever.
    Pass smoothing=0 for the raw row-normalized matrix.
    """
    emotions, _, B = load_observation_model(model_dir, smoothing)
    return emotions, B


# --------------------------------------------------------------------------------------------
# Spoken text: make typed questions and speech-recogniser transcripts look alike
# --------------------------------------------------------------------------------------------

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'"})


def normalize_spoken(text):
    """Canonical form of a question that is the same whether it was typed or transcribed from speech.

    A speech recogniser writes the same words with different punctuation than the dataset (it joins
    "X. Why ...?" into "X, why ...?", never writes "!" or "?!", and starts sentences in lower case),
    and the transformer encoder learned the dataset's punctuation as a cue. This lowercases, keeps
    apostrophes inside words ("i'm"), turns hyphens and slashes into spaces ("on-ramp" -> "on ramp")
    and drops every other punctuation mark. The ASR-robust models (tools/train_asr_robust.py)
    apply it both in training and at prediction time; Kate's original models do not use it.

        normalize_spoken("I'm nervous about this. What if it stops?!")  # -> "i'm nervous about this what if it stops"
    """
    text = str(text).translate(_APOSTROPHES).lower()
    text = re.sub(r"[-/–—]", " ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)        # quote marks, not apostrophes inside words
    text = re.sub(r"[^\w\s']", " ", text)
    return " ".join(text.split())


_TEXT_NORMALIZERS = {None: None, "none": None, "spoken": normalize_spoken}


def _shap_word_tokenizer(text, return_offsets_mapping=True):
    """Split text into words and punctuation marks for SHAP's text masker.

    SHAP's built-in regex tokenizer drops trailing punctuation (the "?" in most questions), so the
    model would never see it. Here each word or punctuation run is its own token, carrying its
    trailing whitespace so that joining the tokens rebuilds the original text exactly.
    """
    matches = list(re.finditer(r"\w+\s*|[^\w\s]+\s*", text))
    out = {"input_ids": [m.group() for m in matches]}
    if return_offsets_mapping:
        out["offset_mapping"] = [m.span() for m in matches]
    return out


class EmotionPredictor:
    """Shared interface: subclasses implement _logits(list_of_questions) -> (batch, num_classes) tensor."""

    def __init__(self, id_to_emotion, device="cpu"):
        self.id_to_emotion = id_to_emotion
        self.device = torch.device(device)
        # Applied to every question before the model's own preprocessing; set by load_predictor from
        # predictor_config.json's "text_normalization" ("spoken" -> normalize_spoken). None for the
        # notebooks' models, which see the raw question exactly as before.
        self.normalize = None
        # Logits are divided by this before the softmax (temperature scaling, tools/calibrate_temperature.py).
        # 1.0 leaves every model exactly as trained; the winning label never depends on it.
        self.temperature = 1.0

    def _logits(self, questions):
        raise NotImplementedError

    def _prepared(self, questions):
        return [self.normalize(q) for q in questions] if self.normalize else list(questions)

    def predict_proba(self, questions):
        """Return {emotion: probability} for one question, or a list of those for a list of questions."""
        single = isinstance(questions, str)
        batch = [questions] if single else list(questions)
        with torch.no_grad():
            probs = torch.softmax(self._logits(self._prepared(batch)) / self.temperature, dim=-1).cpu()
        results = [
            {self.id_to_emotion[i]: float(p[i]) for i in sorted(self.id_to_emotion)}
            for p in probs
        ]
        return results[0] if single else results

    def predict(self, questions):
        """Return the most likely emotion for one question, or a list of emotions for a list of questions."""
        probs = self.predict_proba(questions)
        if isinstance(probs, dict):
            return max(probs, key=probs.get)
        return [max(p, key=p.get) for p in probs]

    # ---------------------------------------------------------------- SHAP explainability

    def _shap_predict(self, texts):
        """Probability matrix (n, num_classes) for SHAP. SHAP passes a numpy array of strings."""
        # Masked words leave extra spaces behind; collapse them so the model sees normal text.
        texts = [" ".join(str(t).split()) for t in texts]
        with torch.no_grad():
            return torch.softmax(self._logits(self._prepared(texts)) / self.temperature, dim=-1).cpu().numpy()

    def _shap_explainer(self):
        # Built once and reused. The same word-level masker is used for every model so their
        # explanations can be compared side by side. A "masked" word is deleted from the question
        # (mask_token=""), which for the bag-of-words model is exactly "this word's TF-IDF is 0".
        if getattr(self, "_explainer", None) is None:
            masker = shap.maskers.Text(_shap_word_tokenizer, collapse_mask_token=True)
            masker.mask_token = ""  # set after construction: the constructor can't tokenize an empty string
            output_names = [self.id_to_emotion[i] for i in sorted(self.id_to_emotion)]
            self._explainer = shap.Explainer(self._shap_predict, masker, output_names=output_names)
        return self._explainer

    def explain(self, questions, max_evals=500, batch_size=50):
        """SHAP explanation of how each word in the question(s) pushed each emotion's probability.

        Returns a shap.Explanation with shape (num_questions, num_words, num_emotions). For each
        question and emotion, the word values add up to (that emotion's probability) - (its
        probability when every word is removed). Useful views:

            exp = predictor.explain("Why did the car just slam on the brakes?")
            shap.plots.text(exp)                    # interactive per-word highlighting (notebook)
            exp[0, :, "anxious"].values             # per-word contributions to "anxious"
            exp[0].data                             # the words those values line up with

        max_evals caps the number of model calls per question (more = more exact, slower).
        """
        batch = [questions] if isinstance(questions, str) else list(questions)
        explainer = self._shap_explainer()
        tokens = [_shap_word_tokenizer(q)["input_ids"] for q in batch]
        # SHAP's text masker crashes on a question with fewer than two tokens ("Hi", "what"): it can't
        # build a word clustering. With one word the Shapley value is exact and cheap -- the word gets
        # f(question) - f(no words) -- so work those out directly and send the rest through SHAP.
        long_rows = [i for i, t in enumerate(tokens) if len(t) >= 2]
        if len(long_rows) == len(batch):
            return explainer(batch, max_evals=max_evals, batch_size=batch_size, silent=True)

        values, base_values, data = [None] * len(batch), [None] * len(batch), [None] * len(batch)
        if long_rows:
            exp = explainer([batch[i] for i in long_rows], max_evals=max_evals, batch_size=batch_size, silent=True)
            for j, i in enumerate(long_rows):
                values[i], base_values[i], data[i] = exp[j].values, exp[j].base_values, exp[j].data
        short_rows = [i for i in range(len(batch)) if i not in long_rows]
        probs = self._shap_predict([""] + [batch[i] for i in short_rows])
        for j, i in enumerate(short_rows):
            base_values[i] = probs[0]
            values[i] = (probs[j + 1] - probs[0])[None, :] if tokens[i] else np.zeros((0, probs.shape[1]))
            data[i] = np.array(tokens[i], dtype=object)
        ragged = np.empty(len(batch), dtype=object)  # rows can have different word counts, as in SHAP's own output
        ragged[:] = values
        return shap.Explanation(values=ragged, base_values=np.stack(base_values), data=tuple(data),
                                output_names=explainer.output_names)

    def top_words(self, question, emotion=None, k=5, max_evals=500):
        """The k words that most raised the probability of `emotion` (default: the predicted emotion).

        Returns (emotion, [(word, shap_value), ...]) sorted from most to least supportive. Negative
        values mean the word pushed *away* from that emotion.
        """
        exp = self.explain(question, max_evals=max_evals)[0]
        if emotion is None:
            emotion = self.predict(question)
        values = exp[:, emotion].values
        words = [w.strip() for w in exp.data]
        ranked = sorted(zip(words, values.tolist()), key=lambda wv: wv[1], reverse=True)
        return emotion, [(w, v) for w, v in ranked if w][:k]


# --------------------------------------------------------------------------------------------
# Bag of words (TF-IDF + MLP) -- matches bag_of_words.ipynb
# --------------------------------------------------------------------------------------------

class VectorClassifierMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class BagOfWordsPredictor(EmotionPredictor):
    def __init__(self, model_dir, config, device="cpu"):
        super().__init__(config["id_to_emotion"], device)
        import joblib
        import nltk
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize

        for resource, name in [("corpora/stopwords", "stopwords"), ("tokenizers/punkt_tab", "punkt_tab")]:
            try:
                nltk.data.find(resource)
            except LookupError:
                nltk.download(name, quiet=True)

        self._word_tokenize = word_tokenize
        self.stop_words = set(stopwords.words("english"))
        self.vectorizer = joblib.load(Path(model_dir) / "tfidf_vectorizer.joblib")

        self.model = VectorClassifierMLP(config["input_dim"], config["hidden_dim"], config["num_classes"])
        self.model.load_state_dict(torch.load(Path(model_dir) / "model.pt", map_location="cpu"))
        self.model.to(self.device).eval()

    def preprocess(self, text):
        """Same preprocessing as the notebook: lowercase, tokenize, drop punctuation and stopwords."""
        words = self._word_tokenize(text.lower())
        return " ".join(w for w in words if w.isalnum() and w not in self.stop_words)

    def _logits(self, questions):
        features = self.vectorizer.transform([self.preprocess(q) for q in questions])
        x = torch.tensor(features.toarray(), dtype=torch.float32, device=self.device)
        return self.model(x)


# --------------------------------------------------------------------------------------------
# Transformer encoder trained from scratch -- matches transformer_encoder.ipynb
# --------------------------------------------------------------------------------------------

def basic_tokenizer(text):
    """Lowercase, then split into words and individual punctuation marks."""
    return re.findall(r"\w+|[^\w\s]", text.lower())


class Embeddings(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.emb(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1), :])


class SingleHeadAttention(nn.Module):
    def __init__(self, d_model, d_head_size):
        super().__init__()
        self.lin_key = nn.Linear(d_model, d_head_size, bias=False)
        self.lin_query = nn.Linear(d_model, d_head_size, bias=False)
        self.lin_value = nn.Linear(d_model, d_head_size, bias=False)
        self.d_head_size = d_head_size

    def forward(self, x, mask=None):
        query, key, value = self.lin_query(x), self.lin_key(x), self.lin_value(x)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.d_head_size)
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
        return torch.matmul(scores.softmax(dim=-1), value)


class MultiHeadAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super().__init__()
        assert d_model % h == 0
        d_k = d_model // h
        self.multi_head = nn.ModuleList([SingleHeadAttention(d_model, d_k) for _ in range(h)])
        self.lin_agg = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        return self.lin_agg(torch.cat([head(x, mask) for head in self.multi_head], dim=-1))


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.a_2 = nn.Parameter(torch.ones(d_model))
        self.b_2 = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class ResidualConnection(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x1, x2):
        return self.dropout(self.norm(x1 + x2))


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))


class SingleEncoder(nn.Module):
    def __init__(self, d_model, self_attn, feed_forward, dropout):
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.res_1 = ResidualConnection(d_model, dropout)
        self.res_2 = ResidualConnection(d_model, dropout)
        self.d_model = d_model

    def forward(self, x, mask=None):
        x_res_1 = self.res_1(x, self.self_attn(x, mask))
        return self.res_2(x_res_1, self.feed_forward(x_res_1))


class EncoderBlocks(nn.Module):
    def __init__(self, layer, N):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = LayerNorm(layer.d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class TransformerEncoderModel(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, d_ff, N, num_classes, pad_idx, dropout=0.1):
        super().__init__()
        assert d_model % nhead == 0, "nheads must divide evenly into d_model"
        self.pad_idx = pad_idx
        self.emb = Embeddings(d_model, vocab_size)
        self.pos_encoder = PositionalEncoding(d_model=d_model, dropout=dropout)
        attn = MultiHeadAttention(nhead, d_model)
        ff = FeedForward(d_model, d_ff, dropout)
        self.transformer_encoder = EncoderBlocks(SingleEncoder(d_model, attn, ff, dropout), N)
        self.classifier = nn.Linear(d_model, num_classes)
        self.d_model = d_model

    def forward(self, tokens):
        mask = tokens != self.pad_idx
        x = self.pos_encoder(self.emb(tokens))
        x = self.transformer_encoder(x, mask)
        mask_f = mask.unsqueeze(-1).float()
        x = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
        return self.classifier(x)


class TransformerEncoderPredictor(EmotionPredictor):
    def __init__(self, model_dir, config, device="cpu"):
        super().__init__(config["id_to_emotion"], device)
        with open(Path(model_dir) / "vocab.json", encoding="utf-8") as f:
            vocab = json.load(f)
        self.stoi = {token: idx for idx, token in enumerate(vocab["itos"])}
        self.unk_idx = vocab["unk_idx"]
        self.pad_idx = vocab["pad_idx"]

        self.model = TransformerEncoderModel(
            vocab_size=len(vocab["itos"]),
            d_model=config["d_model"],
            nhead=config["nhead"],
            d_ff=config["d_ff"],
            N=config["N"],
            num_classes=config["num_classes"],
            pad_idx=self.pad_idx,
            dropout=config["dropout"],
        )
        self.model.load_state_dict(torch.load(Path(model_dir) / "model.pt", map_location="cpu"))
        self.model.to(self.device).eval()

    def _logits(self, questions):
        sequences = [[self.stoi.get(t, self.unk_idx) for t in basic_tokenizer(q)] for q in questions]
        max_len = max(len(s) for s in sequences)
        padded = [s + [self.pad_idx] * (max_len - len(s)) for s in sequences]
        logits = self.model(torch.tensor(padded, dtype=torch.long, device=self.device))
        # An empty question (SHAP asks about the question with every word removed) is all padding when
        # batched with longer ones; attention then masks every position and returns NaN. On its own it
        # pools to the zero vector, so give it that same output here.
        empty = torch.tensor([not s for s in sequences], device=self.device)
        if empty.any():
            no_words = self.model.classifier(torch.zeros(1, self.model.d_model, device=self.device))
            logits = torch.where(empty.unsqueeze(-1), no_words, logits)
        return logits


# --------------------------------------------------------------------------------------------
# Fine-tuned GPT-2 -- matches fine_tune_gpt.ipynb
# --------------------------------------------------------------------------------------------

class GPT2Predictor(EmotionPredictor):
    def __init__(self, model_dir, config, device="cpu"):
        super().__init__(config["id_to_emotion"], device)
        from transformers import GPT2ForSequenceClassification, GPT2Tokenizer

        self.tokenizer = GPT2Tokenizer.from_pretrained(model_dir)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = GPT2ForSequenceClassification.from_pretrained(model_dir)
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.to(self.device).eval()

    def _logits(self, questions):
        # GPT-2 can't run on zero tokens (SHAP asks about the question with every word removed),
        # so an empty question becomes just the end-of-text token.
        questions = [q if q.strip() else self.tokenizer.eos_token for q in questions]
        inputs = self.tokenizer(questions,padding=True, truncation=True, return_tensors="pt").to(self.device)
        return self.model(**inputs).logits


# --------------------------------------------------------------------------------------------

_PREDICTORS = {
    "bag_of_words": BagOfWordsPredictor,
    "transformer_encoder": TransformerEncoderPredictor,
    "gpt2": GPT2Predictor,
}


def load_temperature(model_dir):
    """The temperature saved in model_dir/temperature.json by tools/calibrate_temperature.py (1.0 if none).
    Opt-in: load_predictor does not apply it; set predictor.temperature to use it."""
    path = Path(model_dir) / "temperature.json"
    return float(json.loads(path.read_text(encoding="utf-8"))["temperature"]) if path.exists() else 1.0


def at_temperature(probs, temperature, applied=1.0):
    """{emotion: p} computed at temperature `applied` -> the same at `temperature`. softmax(z / T) is
    proportional to softmax(z) ** (1 / T), so this is p ** (applied / temperature), renormalised:
    the probabilities can be rescaled without the logits or the predictor."""
    power = applied / temperature
    if power == 1:
        return dict(probs)
    scaled = {e: p ** power for e, p in probs.items()}
    total = sum(scaled.values())
    return {e: v / total for e, v in scaled.items()}


def load_predictor(model_dir, device="cpu"):
    """Load any model saved by one of the notebooks. model_dir is its folder under saved_models/.

    Raises ModelNotAvailableError (with instructions) if the model hasn't been saved yet, its weights
    are missing, or a library it needs isn't installed; WeightsMismatchError (a subclass) if the folder
    pins its weights in weights.sha256 and the file there is a different one.
    """
    config = _read_config(model_dir)
    model_type = config.get("model_type")
    if model_type not in _PREDICTORS:
        raise ModelNotAvailableError(f"Unknown model_type {model_type!r} in {Path(model_dir) / PREDICTOR_CONFIG}.")
    # Models retrained by a script (e.g. tools/train_asr_robust.py) name it in "trained_by"
    notebook = config.get("trained_by", _NOTEBOOKS[model_type])
    normalization = config.get("text_normalization")
    if normalization not in _TEXT_NORMALIZERS:
        raise ModelNotAvailableError(
            f"Unknown text_normalization {normalization!r} in {Path(model_dir) / PREDICTOR_CONFIG}."
        )

    # The weights are the file most likely to be missing: GPT-2's are gitignored (~480 MB), so a fresh
    # clone has the gpt2/ folder and its config but nothing to load.
    weight_files = {
        "bag_of_words": ["model.pt"],
        "transformer_encoder": ["model.pt"],
        "gpt2": ["model.safetensors", "pytorch_model.bin"],  # either format works with from_pretrained
    }[model_type]
    if not any((Path(model_dir) / f).exists() for f in weight_files):
        if (Path(model_dir) / WEIGHTS_PIN_FILE).exists():  # pinned: only that exact file will do
            fix = (f"These weights are pinned ({WEIGHTS_PIN_FILE}): get the file from the team (the Box data bundle "
                   f"ttyw-data.zip; run `python install.py` at the repo root, see SETUP.md and the README, "
                   f"'GPT-2 weights') rather than re-running {notebook}, which gives different weights.")
        else:
            fix = f"Run {notebook} (including its 'Save model' section) to regenerate them."
        raise ModelNotAvailableError(
            f"{model_type} weights not found in {model_dir} (expected {' or '.join(weight_files)}). {fix}"
        )
    verify_pinned_weights(model_dir)

    try:
        predictor = _PREDICTORS[model_type](model_dir, config, device)
        predictor.normalize = _TEXT_NORMALIZERS[normalization]
        return predictor
    except ImportError as e:
        raise ModelNotAvailableError(f"Can't load {model_type}: {e}. Install the missing package and retry.") from e
    except (OSError, RuntimeError, ValueError, KeyError) as e:
        # e.g. a corrupt or half-written weights file, or weights saved from a different architecture
        raise ModelNotAvailableError(
            f"Couldn't load {model_type} from {model_dir}: {e}. Re-run {notebook} to save it again."
        ) from e
