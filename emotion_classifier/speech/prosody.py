"""Vocal arousal as the HMM's audio channel, plus plain-language voice cues for the "reason" text.

Default path (no per-passenger state): the pretrained model's raw arousal score (~0..1) is binned
with fixed cutoffs into low / mid / high and enters the HMM at full weight from the first question.

Optional "plus" feature, `baseline: true` in saved_models/prosody_arousal/predictor_config.json (or
`--baseline` on the CLI): arousal is measured against that passenger's own level, z = arousal -
baseline, where the baseline is the running mean of the passenger's first few questions (or of
neutral sentences passed to `calibrate`). Bins then use cutoffs on z, the sensor model is the
baseline-mode matrix, and until a baseline exists z is taken against a population mean at reduced
weight. In the design doc's check (section 5.2) per-speaker normalisation raised fear-vs-neutral
AUC from 0.76 to 0.80 on acted clips; it costs a per-passenger state and a calibration turn.

Either way the channel abstains (observation None) on clips with too little speech or too much
noise, and the cues are phrased as observations the passenger can correct, never as a diagnosis.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import audio as audio_mod

EC_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SENSOR_DIR = EC_DIR / "saved_models" / "prosody_arousal"
OBSERVATIONS = ["low", "mid", "high"]
VOICE_WORDS = {"low": "calm / low energy", "mid": "moderate", "high": "tense / activated"}


def load_prosody_config(sensor_dir=DEFAULT_SENSOR_DIR):
    with open(Path(sensor_dir) / "predictor_config.json", encoding="utf-8") as f:
        return json.load(f)


def arousal_bin(value, cutoffs):
    """low if value < low_below, high if value >= high_from, otherwise mid."""
    if value < cutoffs["low_below"]:
        return "low"
    if value >= cutoffs["high_from"]:
        return "high"
    return "mid"


@dataclass
class VoiceFeatures:
    """Interpretable prosody, measured on the voiced part of the clip."""
    pitch_hz: float | None = None       # median F0
    pitch_spread_hz: float | None = None  # interquartile range of F0: how much the pitch moves
    loudness_db: float | None = None    # median frame RMS, dBFS
    rate_wps: float | None = None       # words per second between the first and last word


@dataclass
class Measurement:
    """What analyze() gets from the audio alone (the expensive part; can run beside the recogniser)."""
    arousal: float | None
    signal: audio_mod.SignalQuality
    features: VoiceFeatures


@dataclass
class ProsodyEstimate:
    arousal: float | None              # raw model score, ~0..1; None if not computed
    arousal_z: float | None            # arousal - passenger baseline (baseline mode only)
    bin: str | None                    # "low" / "mid" / "high", or None when the channel abstains
    weight: float                      # HMM channel weight to use with `bin`
    mode: str                          # "raw" or "baseline"
    audio_quality: float               # 0..1
    voiced_s: float
    snr_db: float | None
    abstain_reason: str | None = None
    cues: list = field(default_factory=list)   # short phrases for the reason line
    features: VoiceFeatures = field(default_factory=VoiceFeatures)
    baseline: float | None = None      # the baseline used (baseline mode)

    def to_dict(self):
        return asdict(self)


def voice_features(pcm16k, segments, words=None):
    """Pitch (librosa YIN), loudness and speaking rate. Cheap (tens of ms for a 5 s clip)."""
    import librosa

    feats = VoiceFeatures()
    voiced = audio_mod.trim_to_speech(pcm16k, segments, pad_s=0.0) if segments else np.asarray(pcm16k)
    if len(voiced) >= 2048:
        frame, hop = 1024, 160
        rms = librosa.feature.rms(y=voiced, frame_length=frame, hop_length=hop)[0]
        loud = rms > (np.max(rms) * 0.1 if len(rms) else 0)
        if loud.any():
            feats.loudness_db = float(20 * np.log10(np.median(rms[loud]) + 1e-9))
            f0 = librosa.yin(voiced, fmin=65, fmax=400, sr=audio_mod.SAMPLE_RATE, frame_length=frame, hop_length=hop)
            n = min(len(f0), len(loud))
            f0 = f0[:n][loud[:n]]
            f0 = f0[(f0 > 66) & (f0 < 399)]  # drop frames pinned at the search limits (unvoiced)
            if len(f0) >= 5:
                feats.pitch_hz = float(np.median(f0))
                feats.pitch_spread_hz = float(np.subtract(*np.percentile(f0, [75, 25])))
    if words and len(words) >= 3:
        span = words[-1][2] - words[0][1]
        if span > 0.5:
            feats.rate_wps = float(len(words) / span)
    return feats


class ProsodyEstimator:
    """Vocal arousal for the audio channel, per passenger.

        prosody = ProsodyEstimator()                      # raw-score mode, audeering backend
        est = prosody.estimate(pcm16k, passenger_id="p1", words=transcript.words)
        est.bin, est.weight, est.cues                      # -> "high", 1.0, ["voice arousal 0.63 (high)", ...]

    backend: "audeering" (default, CC BY-NC-SA) or "odyssey" (MIT), or an object with an
    arousal(pcm16k) method (tests use a fake). baseline: None reads the config's "baseline" flag.
    """

    def __init__(self, sensor_dir=DEFAULT_SENSOR_DIR, backend=None, baseline=None, device="cpu", cpu_threads=4):
        self.sensor_dir = Path(sensor_dir)
        self.config = load_prosody_config(self.sensor_dir)
        self.baseline_enabled = bool(self.config.get("baseline", False) if baseline is None else baseline)
        if backend is None or isinstance(backend, str):
            from .arousal_models import load_arousal_model

            self.backend_name = backend or self.config["backend"]
            self.model = load_arousal_model(self.backend_name, device=device, cpu_threads=cpu_threads)
        else:
            self.backend_name = getattr(backend, "name", "custom")
            self.model = backend
        self.abstain = self.config["abstain"]
        self._baselines = {}   # passenger -> {"arousal": [...], "features": [VoiceFeatures, ...]}

    # ---------------------------------------------------------------- configuration
    @property
    def mode(self):
        return "baseline" if self.baseline_enabled else "raw"

    def _mode_config(self):
        if self.baseline_enabled:
            return self.config["baseline_mode"]
        return self.config["raw_mode"]

    def cutoffs(self):
        cfg = self._mode_config()["cutoffs"]
        return cfg.get(self.backend_name, cfg[self.config["backend"]])

    @property
    def sensor_file(self):
        """The audio channel's sensor model (confusion matrix) for the current mode."""
        return self.sensor_dir / self._mode_config()["sensor_file"]

    def sensor_matches_backend(self):
        with open(self.sensor_file, encoding="utf-8") as f:
            return json.load(f).get("backend") == self.backend_name

    # ---------------------------------------------------------------- per-passenger baseline (optional)
    def calibrate(self, passenger_id, clips):
        """Set a passenger's baseline to the mean of all usable neutral recordings (baseline mode only); returns it."""
        usable = [m for m in map(self.analyze, clips) if not self._abstain_reason(m)]
        if usable:
            self._baselines[passenger_id] = {"arousal": [m.arousal for m in usable],
                                             "features": [m.features for m in usable]}
        return self.baseline_of(passenger_id)

    def baseline_of(self, passenger_id):
        b = self._baselines.get(passenger_id)
        return float(np.mean(b["arousal"])) if b and b["arousal"] else None

    def _record_baseline(self, passenger_id, m):
        b = self._baselines.setdefault(passenger_id, {"arousal": [], "features": []})
        if len(b["arousal"]) < self.config["baseline_mode"]["baseline_turns"]:
            b["arousal"].append(m.arousal)
            b["features"].append(m.features)

    def forget(self, passenger_id=None):
        """Drop one passenger's baseline, or everyone's."""
        if passenger_id is None:
            self._baselines.clear()
        else:
            self._baselines.pop(passenger_id, None)

    def baselines(self):
        return {p: {"arousal": list(b["arousal"]), "features": [asdict(f) for f in b["features"]]}
                for p, b in self._baselines.items()}

    def load_baselines(self, data):
        self._baselines = {p: {"arousal": list(b["arousal"]), "features": [VoiceFeatures(**f) for f in b["features"]]}
                           for p, b in data.items()}

    # ---------------------------------------------------------------- estimation
    def analyze(self, pcm16k):
        """Audio-only measurements: VAD, signal quality, arousal (on the speech part), pitch/loudness."""
        segments = audio_mod.speech_segments(pcm16k)
        signal = audio_mod.signal_quality(pcm16k, segments)
        arousal = None
        if signal.voiced_s > 0:
            arousal = float(self.model.arousal(audio_mod.trim_to_speech(pcm16k, segments)))
        features = voice_features(pcm16k, segments)
        return Measurement(arousal, signal, features)

    def _abstain_reason(self, m):
        if m.arousal is None or m.signal.voiced_s <= 0:
            return "no speech detected"
        if m.signal.voiced_s < self.abstain["min_voiced_s"]:
            return f"too little speech ({m.signal.voiced_s:.1f} s < {self.abstain['min_voiced_s']} s)"
        if m.signal.snr_db is not None and m.signal.snr_db < self.abstain["min_snr_db"]:
            return f"too noisy (SNR {m.signal.snr_db:.0f} dB < {self.abstain['min_snr_db']} dB)"
        return None

    def score(self, m, passenger_id="passenger", words=None):
        """Turn a Measurement into the channel observation for this passenger (updates the baseline)."""
        if words:
            span = words[-1][2] - words[0][1]
            if len(words) >= 3 and span > 0.5:
                m.features.rate_wps = float(len(words) / span)
        reason = self._abstain_reason(m)
        est = ProsodyEstimate(arousal=m.arousal, arousal_z=None, bin=None, weight=0.0, mode=self.mode,
                              audio_quality=m.signal.quality, voiced_s=m.signal.voiced_s,
                              snr_db=m.signal.snr_db, abstain_reason=reason, features=m.features)
        if reason:
            est.cues = [f"voice not used: {reason}"]
            return est

        cutoffs = self.cutoffs()
        if not self.baseline_enabled:
            est.bin = arousal_bin(m.arousal, cutoffs)
            est.weight = 1.0
            est.cues = self._absolute_cues(m, est.bin)
            return est

        bm = self.config["baseline_mode"]
        base = self.baseline_of(passenger_id)
        if base is None:
            pop = bm["population_mean"]
            pop = pop.get(self.backend_name, pop[self.config["backend"]]) if isinstance(pop, dict) else pop
            est.arousal_z = m.arousal - pop
            est.weight = bm["weight_before_baseline"]
            est.baseline = pop
            ref_feats = None
        else:
            est.arousal_z = m.arousal - base
            est.weight = 1.0
            est.baseline = base
            ref_feats = self._baselines[passenger_id]["features"]
        est.bin = arousal_bin(est.arousal_z, cutoffs)
        est.cues = self._relative_cues(m, est, ref_feats)
        self._record_baseline(passenger_id, m)
        return est

    def estimate(self, pcm16k, passenger_id="passenger", words=None):
        return self.score(self.analyze(pcm16k), passenger_id, words)

    # ---------------------------------------------------------------- cue phrasing
    @staticmethod
    def _feature_phrases(f):
        out = []
        if f.pitch_hz is not None:
            out.append(f"pitch {f.pitch_hz:.0f} Hz (moves {f.pitch_spread_hz:.0f} Hz)")
        if f.loudness_db is not None:
            out.append(f"level {f.loudness_db:.0f} dBFS")
        if f.rate_wps is not None:
            out.append(f"{f.rate_wps:.1f} words/s")
        return out

    def _absolute_cues(self, m, b):
        c = self.cutoffs()
        where = {"low": f"below {c['low_below']:.2f}", "mid": f"{c['low_below']:.2f}-{c['high_from']:.2f}",
                 "high": f"{c['high_from']:.2f} or above"}[b]
        return [f"voice sounds {VOICE_WORDS[b]} (arousal {m.arousal:.2f}, {where})"] + self._feature_phrases(m.features)

    def _relative_cues(self, m, est, ref_feats):
        sign = "+" if est.arousal_z >= 0 else ""
        if ref_feats is None:
            head = (f"voice sounds {VOICE_WORDS[est.bin]} (arousal {m.arousal:.2f}, {sign}{est.arousal_z:.2f} vs a "
                    f"typical voice; no baseline for this passenger yet, so it counts at weight {est.weight:g})")
            return [head] + self._feature_phrases(m.features)
        cues = [f"voice sounds {VOICE_WORDS[est.bin]} ({sign}{est.arousal_z:.2f} arousal vs your first questions)"]
        f = m.features

        def mean_of(attr):
            vals = [getattr(r, attr) for r in ref_feats if getattr(r, attr) is not None]
            return float(np.mean(vals)) if vals else None

        p0, l0, r0 = mean_of("pitch_hz"), mean_of("loudness_db"), mean_of("rate_wps")
        if f.pitch_hz is not None and p0:
            cues.append(f"pitch {100 * (f.pitch_hz / p0 - 1):+.0f}% vs your baseline")
        if f.loudness_db is not None and l0 is not None:
            cues.append(f"{f.loudness_db - l0:+.1f} dB vs your baseline")
        if f.rate_wps is not None and r0:
            cues.append(f"speaking {f.rate_wps:.1f} vs {r0:.1f} words/s")
        return cues
