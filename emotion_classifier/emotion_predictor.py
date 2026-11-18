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
import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn

PREDICTOR_CONFIG = "predictor_config.json"


def _read_config(model_dir):
    with open(Path(model_dir) / PREDICTOR_CONFIG, encoding="utf-8") as f:
        config = json.load(f)
    # JSON object keys are always strings; turn the class IDs back into ints
    config["id_to_emotion"] = {int(k): v for k, v in config["id_to_emotion"].items()}
    return config


def write_config(model_dir, config):
    """Used by the notebooks to save the settings needed to rebuild a model."""
    with open(Path(model_dir) / PREDICTOR_CONFIG, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


class EmotionPredictor:
    """Shared interface: subclasses implement _logits(list_of_questions) -> (batch, num_classes) tensor."""

    def __init__(self, id_to_emotion, device="cpu"):
        self.id_to_emotion = id_to_emotion
        self.device = torch.device(device)

    def _logits(self, questions):
        raise NotImplementedError

    def predict_proba(self, questions):
        """Return {emotion: probability} for one question, or a list of those for a list of questions."""
        single = isinstance(questions, str)
        batch = [questions] if single else list(questions)
        with torch.no_grad():
            probs = torch.softmax(self._logits(batch), dim=-1).cpu()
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
        return self.model(torch.tensor(padded, dtype=torch.long, device=self.device))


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
        inputs = self.tokenizer(questions, padding=True, truncation=True, return_tensors="pt").to(self.device)
        return self.model(**inputs).logits


# --------------------------------------------------------------------------------------------

_PREDICTORS = {
    "bag_of_words": BagOfWordsPredictor,
    "transformer_encoder": TransformerEncoderPredictor,
    "gpt2": GPT2Predictor,
}


def load_predictor(model_dir, device="cpu"):
    """Load any model saved by one of the notebooks. model_dir is its folder under saved_models/."""
    config = _read_config(model_dir)
    return _PREDICTORS[config["model_type"]](model_dir, config, device)
