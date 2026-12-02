"""Pretrained speech-emotion models that score vocal arousal (calm <-> activated/tense), pluggable.

Only arousal is used. These models also output valence, but on speech they partly re-read the
words (design doc 5.2), so a valence channel would count the text classifier's evidence twice.

| key        | model                                                    | licence                       |
|------------|----------------------------------------------------------|-------------------------------|
| audeering  | audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim    | CC BY-NC-SA 4.0 (research and |
|  (default) | (Wagner et al. 2023; MSP-Podcast; the model the design   | teaching only, no commercial  |
|            | doc measured)                                            | use)                          |
| odyssey    | 3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes         | MIT                           |
|            | (Odyssey 2024 challenge baseline; WavLM-large, MSP-Podcast)|                             |

Both output arousal on roughly 0..1, but their scales differ: bin cutoffs and the sensor matrix in
saved_models/prosody_arousal/ belong to one backend and must be re-measured after switching.

Weights are downloaded at runtime into the Hugging Face cache (HF_HOME), pinned to the revisions
below, and never stored in this repository. Neither model's own code is executed: the heads are
declared here, exactly as on the model cards, and the weights are loaded into them.
"""

import numpy as np

AUDEERING = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
AUDEERING_REVISION = "6eba34a2485ea31cb03600241787c3a5edab8626"
ODYSSEY = "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"
ODYSSEY_REVISION = "00d0e12ba9bf957f5aeea36e8663c8c61cb50ac9"
WAVLM_LARGE = "microsoft/wavlm-large"            # only its config.json is fetched (architecture)
WAVLM_LARGE_REVISION = "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"

BACKEND_INFO = {
    "audeering": {"model_id": AUDEERING, "revision": AUDEERING_REVISION, "licence": "CC BY-NC-SA 4.0"},
    "odyssey": {"model_id": ODYSSEY, "revision": ODYSSEY_REVISION, "licence": "MIT"},
}


class ArousalModel:
    """Interface: arousal(pcm16k) -> float, roughly 0 (calm, low energy) .. 1 (activated, tense)."""

    name = "base"

    def arousal(self, pcm16k):
        raise NotImplementedError


class AudeeringArousal(ArousalModel):
    """wav2vec 2.0 large (robust, pruned to 12 layers) fine-tuned on MSP-Podcast for arousal,
    dominance and valence; outputs in that order (model card)."""

    name = "audeering"

    def __init__(self, device="cpu", cpu_threads=None):
        import torch
        import torch.nn as nn
        from transformers import Wav2Vec2FeatureExtractor
        from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

        if cpu_threads:
            torch.set_num_threads(cpu_threads)

        class RegressionHead(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.dense = nn.Linear(config.hidden_size, config.hidden_size)
                self.dropout = nn.Dropout(config.final_dropout)
                self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

            def forward(self, features):
                x = torch.tanh(self.dense(self.dropout(features)))
                return self.out_proj(self.dropout(x))

        class EmotionModel(Wav2Vec2PreTrainedModel):
            def __init__(self, config):
                super().__init__(config)
                self.wav2vec2 = Wav2Vec2Model(config)
                self.classifier = RegressionHead(config)
                self.post_init()  # the model card's init_weights(), renamed in transformers 5

            def forward(self, input_values):
                pooled = torch.mean(self.wav2vec2(input_values)[0], dim=1)
                return self.classifier(pooled)

        self._torch = torch
        self.device = torch.device(device)
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(AUDEERING, revision=AUDEERING_REVISION)
        self.model = EmotionModel.from_pretrained(
            AUDEERING, revision=AUDEERING_REVISION, use_safetensors=True
        ).to(self.device).eval()

    def arousal(self, pcm16k):
        x = self.extractor(np.asarray(pcm16k, dtype=np.float32), sampling_rate=16000)["input_values"][0]
        with self._torch.no_grad():
            out = self.model(self._torch.from_numpy(np.asarray(x).reshape(1, -1)).to(self.device))
        return float(out[0, 0])


class OdysseyArousal(ArousalModel):
    """WavLM-large + attentive statistics pooling + regression head (Odyssey 2024 baseline);
    outputs arousal, dominance, valence (config id2label). Rebuilt from the repository's
    pipeline_utils.py without trust_remote_code."""

    name = "odyssey"

    def __init__(self, device="cpu", cpu_threads=None):
        import json

        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import WavLMConfig, WavLMModel

        if cpu_threads:
            torch.set_num_threads(cpu_threads)

        def feat_lens(mask):
            wav_lens = torch.sum(mask, dim=1)
            return (torch.div(wav_lens - 1, 16000 * 0.02, rounding_mode="floor") + 1).int().tolist()

        class AttentiveStatisticsPooling(nn.Module):
            def __init__(self, input_size):
                super().__init__()
                self.sap_linear = nn.Linear(input_size, input_size)
                self.attention = nn.Parameter(torch.zeros(input_size, 1))

            def forward(self, xs, mask):
                pooled = []
                for x, n in zip(xs, feat_lens(mask)):
                    x = x[:n].unsqueeze(0)
                    h = torch.tanh(self.sap_linear(x))
                    w = F.softmax(torch.matmul(h, self.attention).squeeze(dim=2), dim=1).view(1, x.size(1), 1)
                    mu = torch.sum(x * w, dim=1)
                    rh = torch.sqrt((torch.sum((x ** 2) * w, dim=1) - mu ** 2).clamp(min=1e-5))
                    pooled.append(torch.cat((mu, rh), 1).squeeze(0))
                return torch.stack(pooled)

        class EmotionRegression(nn.Module):
            def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout):
                super().__init__()
                self.fc = nn.ModuleList([nn.Sequential(
                    nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout))])
                for _ in range(num_layers - 1):
                    self.fc.append(nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout)))
                self.out = nn.Sequential(nn.Linear(hidden_dim, output_dim))
                self.inp_drop = nn.Dropout(dropout)

            def forward(self, x):
                h = self.inp_drop(x)
                for fc in self.fc:
                    h = fc(h)
                return self.out(h)

        class SERModel(nn.Module):
            def __init__(self, cfg, ssl_config):
                super().__init__()
                self.ssl_model = WavLMModel(ssl_config)
                self.pool_model = AttentiveStatisticsPooling(cfg["hidden_size"])
                self.ser_model = EmotionRegression(cfg["hidden_size"] * 2, cfg["hidden_size"],
                                                   cfg["classifier_hidden_layers"], cfg["num_classes"],
                                                   cfg["classifier_dropout_prob"])

            def forward(self, x, mask):
                ssl = self.ssl_model(x, attention_mask=mask).last_hidden_state
                return self.ser_model(self.pool_model(ssl, mask))

        with open(hf_hub_download(ODYSSEY, "config.json", revision=ODYSSEY_REVISION), encoding="utf-8") as f:
            cfg = json.load(f)
        ssl_config = WavLMConfig.from_pretrained(WAVLM_LARGE, revision=WAVLM_LARGE_REVISION)
        model = SERModel(cfg, ssl_config)
        state = load_file(hf_hub_download(ODYSSEY, "model.safetensors", revision=ODYSSEY_REVISION))
        missing, unexpected = model.load_state_dict(state, strict=False)
        # WavLM checkpoints may carry or omit a few non-learned buffers; anything else is a real mismatch
        real_missing = [k for k in missing if "masked_spec_embed" not in k]
        if real_missing or unexpected:
            raise RuntimeError(f"Odyssey weights don't match: missing {real_missing[:5]}, unexpected {unexpected[:5]}")
        self._torch = torch
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.mean, self.std = float(cfg["mean"]), float(cfg["std"])
        self.arousal_index = [int(k) for k, v in cfg["id2label"].items() if v == "arousal"][0]

    def arousal(self, pcm16k):
        torch = self._torch
        x = (np.asarray(pcm16k, dtype=np.float32) - self.mean) / (self.std + 1e-6)
        wav = torch.from_numpy(x).unsqueeze(0).to(self.device)
        mask = torch.ones_like(wav, dtype=torch.long)
        with torch.no_grad():
            return float(self.model(wav, mask)[0, self.arousal_index])


BACKENDS = {"audeering": AudeeringArousal, "odyssey": OdysseyArousal}


def load_arousal_model(name, **kwargs):
    if name not in BACKENDS:
        raise ValueError(f"Unknown arousal backend {name!r}; choose one of {sorted(BACKENDS)}")
    return BACKENDS[name](**kwargs)
