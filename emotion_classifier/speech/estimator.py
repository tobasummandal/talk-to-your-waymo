"""EmotionEstimator: the passenger's state from what they say and how they say it.

The planned `EmotionEstimator` of docs/INTEGRATION.md section 2, wrapping Kate's code rather than
re-implementing it: her classifier labels the question text, her HMM (hmm.py) fuses that label with
the voice's arousal bin over the ride, and the answer style is chosen from the HMM belief by expected
cost (style.py). Every result carries {state, confidence, reason}, as the integration plan specifies.

Three HMM channels, each with the sensor model measured for its kind of input. A typed question is
soft evidence: the HMM weighs each emotion by the classifier's calibrated probability, so a clear
question moves the belief a lot and a borderline one only a little. A transcript stays a label with
the transcript matrix, which measures speech-recognition errors that the typed temperature does not.

| channel       | observation                         | sensor model                                         |
|---------------|-------------------------------------|------------------------------------------------------|
| "text"        | classifier probabilities of a typed  | the probabilities themselves, temperature-scaled     |
|               | question (its label if the model has | (<text model>/temperature.json); without that file, |
|               | no temperature.json)                 | <text model>/confusion_matrix.json                  |
| "speech_text" | classifier label of a transcript    | <text model>/confusion_matrix_asr.json (typed matrix  |
|               |                                     | if the model has none; the result says so)           |
| "audio"       | arousal bin low / mid / high        | saved_models/prosody_arousal/ (calm and anxious rows |
|               |                                     | measured on acted corpora; curious, confused assumed)|

    estimator = EmotionEstimator()                          # text model: saved_models/gpt2_plain
    result = estimator.observe_speech(turn)                 # turn: speech.turn.SpeechTurn
    result["state"], result["style"], result["reason"]
    estimator.observe_text("Why did we stop?")              # a typed question: text channel only
    estimator.set_override("anxious")                       # the passenger pins a state
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import emotion_predictor
from hmm import HMM

from . import style as style_mod
from .prosody import DEFAULT_SENSOR_DIR, VOICE_WORDS, load_prosody_config, mode_sensor_file
from .transcriber import MAX_NO_SPEECH_PROB, MIN_ASR_LOGPROB

EC_DIR = Path(__file__).resolve().parents[1]
SAVED_MODELS = EC_DIR / "saved_models"
# The system's classifier: Kate's GPT-2 recipe retrained with questions without helper cues
# (tools/train_gpt2_plain.py), temperature-scaled (temperature.json); Kate's original is saved_models/gpt2
DEFAULT_TEXT_MODEL = SAVED_MODELS / "gpt2_plain"
ASR_MATRIX = "confusion_matrix_asr.json"

TEXT, SPEECH_TEXT, AUDIO = "text", "speech_text", "audio"


def incongruent(text_label, audio_bin):
    """Words and voice disagree: calm or curious words in a tense voice, or anxious words said calmly."""
    if text_label is None or audio_bin is None:
        return False
    return (text_label in ("calm", "curious") and audio_bin == "high") or (text_label == "anxious" and audio_bin == "low")


def default_audio_sensor(sensor_dir=None, baseline=None, backend=None):
    """The voice sensor-model file the config selects: baseline mode unless the config (or
    `baseline=False`) says raw, for the config's backend unless `backend` is given."""
    sensor_dir = Path(sensor_dir or DEFAULT_SENSOR_DIR)
    config = load_prosody_config(sensor_dir)
    use_baseline = config.get("baseline", True) if baseline is None else baseline
    mode = config["baseline_mode" if use_baseline else "raw_mode"]
    return sensor_dir / mode_sensor_file(mode, backend or config["backend"], config["backend"])


class EmotionEstimator:
    def __init__(self, text_model_dir=DEFAULT_TEXT_MODEL, audio_sensor=None, predictor=None,
                 audio_weight=1.0, cost=None, min_asr_logprob=MIN_ASR_LOGPROB, max_no_speech_prob=MAX_NO_SPEECH_PROB,
                 smoothing=1.0, override_log=None):
        """
        text_model_dir: a classifier folder under saved_models/ (its predictor and confusion matrices).
        audio_sensor: the audio channel's matrix file or folder (default: the matrix of the mode and
            backend saved_models/prosody_arousal/predictor_config.json selects; pass
            ProsodyEstimator.sensor_file to match a running ProsodyEstimator).
        predictor: an already loaded predictor for text_model_dir (saves loading it twice).
        audio_weight: multiplies the per-turn weight the prosody estimator gives (1.0 = as given).
        cost: style cost matrix (style.asymmetric_cost(); default 5 for missing an anxious passenger).
        min_asr_logprob / max_no_speech_prob: below / above these the transcript is not trusted, the
            text channel abstains and the result asks the passenger to confirm what was heard.
        override_log: optional JSONL path; passenger overrides are appended there as labels.
        """
        self.text_model_dir = Path(text_model_dir)
        self.predictor = predictor or emotion_predictor.load_predictor(self.text_model_dir)
        self.text_model_name = self.text_model_dir.name
        # Typed questions: the classifier's probabilities at the model's saved temperature, if it has one
        self.text_evidence = "probabilities" if (self.text_model_dir / "temperature.json").exists() else "label"
        self.text_temperature = emotion_predictor.load_temperature(self.text_model_dir)
        asr_matrix = self.text_model_dir / ASR_MATRIX
        self.speech_text_sensor = "asr" if asr_matrix.exists() else "typed"
        self.audio_sensor = Path(audio_sensor) if audio_sensor else default_audio_sensor()
        self.hmm = HMM(channels={
            TEXT: self.text_model_dir,
            SPEECH_TEXT: asr_matrix if asr_matrix.exists() else self.text_model_dir,
            AUDIO: self.audio_sensor,
        }, smoothing=smoothing)
        with open(self.audio_sensor if self.audio_sensor.suffix == ".json" else self.audio_sensor / "confusion_matrix.json",
                  encoding="utf-8") as f:
            self.audio_sensor_status = json.load(f).get("status", "MEASURED")
        self.audio_weight = audio_weight
        self.cost = cost or style_mod.DEFAULT_COST
        self.min_asr_logprob = min_asr_logprob
        self.max_no_speech_prob = max_no_speech_prob
        self.override_log = Path(override_log) if override_log else None
        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self):
        """A new ride: clear the HMM, the turn log and any override."""
        self.hmm.reset()
        self.turns = []          # per turn: {"observations": {...}, "weights": {...}, "transcript": ...}
        self.override = None
        self.override_events = []

    def set_override(self, state):
        """The passenger pins a state (None clears it). It wins over the estimate until cleared, and is
        logged as a label for the latest turn's observations from both channels."""
        if state is not None and state not in self.hmm.emotions:
            raise ValueError(f"Unknown state {state!r}; expected one of {self.hmm.emotions}")
        self.override = state
        if state is not None:
            self._log_override(self.turns[-1] if self.turns else None)

    def _log_override(self, turn):
        event = {"time": time.time(), "override": self.override, "turn": len(self.turns),
                 "observations": turn["observations"] if turn else None,
                 "transcript": turn.get("transcript") if turn else None,
                 "arousal": turn.get("arousal") if turn else None}
        self.override_events.append(event)
        if self.override_log:
            self.override_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.override_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")

    def restore(self, history):
        """Replay earlier turns, each {"observations": {channel: obs}, "weights": {...}}, into a fresh
        HMM (the dashboard keeps the conversation in the page and replays it on every request)."""
        self.hmm.reset()
        self.turns = []
        for t in history:
            obs = {c: dict(o) if isinstance(o, dict) else o for c, o in (t.get("observations") or {}).items()}
            self.hmm.update_multi(obs, t.get("weights") or None)
            self.turns.append({"observations": obs, "weights": t.get("weights") or {}})

    # ---------------------------------------------------------------- observing a turn
    def text_probabilities(self, text):
        """The classifier's probabilities for `text` at the model's saved temperature (as they are when
        the model has none). softmax(z / T) is proportional to softmax(z) ** (1 / T), so the
        predictor's output is rescaled here rather than changing the predictor, which callers may
        share; a temperature the predictor already applies is taken into account."""
        return emotion_predictor.at_temperature(self.predictor.predict_proba(text), self.text_temperature,
                                                applied=getattr(self.predictor, "temperature", 1.0))

    def observe_text(self, text):
        """A typed question: the text channel only. Its observation is the calibrated probabilities
        (or the label, with the typed-text matrix, for a model without temperature.json)."""
        probs = self.text_probabilities(text)
        label = max(probs, key=probs.get)
        channels = {"text": {"label": label, "probabilities": probs, "used": True, "sensor": "typed",
                             "evidence": self.text_evidence, "temperature": self.text_temperature,
                             "model": self.text_model_name, "note": None},
                    "audio": {"bin": None, "used": False, "note": "typed question: no voice"}}
        obs = probs if self.text_evidence == "probabilities" else label
        return self._step({TEXT: obs}, {}, channels, transcript=text)

    def observe_speech(self, turn):
        """A spoken question (speech.turn.SpeechTurn): transcript label on the speech_text channel,
        arousal bin on the audio channel; either abstains when its input is unreliable."""
        text_label, probs, note, needs_confirmation = None, None, None, False
        if not turn.transcript.strip():
            note = "no words recognised"
            needs_confirmation = True
        elif turn.asr_logprob < self.min_asr_logprob or turn.no_speech_prob > self.max_no_speech_prob:
            note = (f"low-confidence transcript (logprob {turn.asr_logprob:.2f}, no-speech "
                    f"{turn.no_speech_prob:.2f}); please confirm what I heard")
            needs_confirmation = True
        else:
            probs = self.text_probabilities(turn.transcript)
            text_label = max(probs, key=probs.get)
        if self.speech_text_sensor == "typed" and text_label is not None:
            note = f"{self.text_model_name} has no {ASR_MATRIX}; using its typed-text sensor model"

        weight = turn.audio_weight * self.audio_weight if turn.arousal_bin is not None else 0.0
        audio_bin = turn.arousal_bin if weight > 0 else None
        channels = {
            "text": {"label": text_label, "probabilities": probs, "used": text_label is not None,
                     "sensor": self.speech_text_sensor, "evidence": "label", "temperature": self.text_temperature,
                     "model": self.text_model_name, "note": note},
            "audio": {"bin": audio_bin, "arousal": turn.arousal, "arousal_z": turn.arousal_z,
                      "weight": weight, "used": audio_bin is not None, "cues": list(turn.voice_cues),
                      "sensor_status": self.audio_sensor_status,
                      "note": turn.audio_abstain_reason if turn.arousal_bin is None else None},
        }
        weights = {AUDIO: weight} if audio_bin is not None and weight != 1 else {}
        return self._step({SPEECH_TEXT: text_label, AUDIO: audio_bin}, weights, channels,
                          transcript=turn.transcript, arousal=turn.arousal,
                          needs_confirmation=needs_confirmation)

    def _step(self, observations, weights, channels, transcript, arousal=None, needs_confirmation=False):
        prior = self.hmm.prior()
        belief = self.hmm.update_multi(observations, weights)
        self.turns.append({"observations": observations, "weights": weights,
                           "transcript": transcript, "arousal": arousal})
        if self.override is not None:
            self._log_override(self.turns[-1])

        most_likely = max(belief, key=belief.get)
        chosen, costs = style_mod.choose_style(belief, self.cost)
        text_label = channels["text"]["label"]
        audio_bin = channels["audio"]["bin"]
        clash = incongruent(text_label, audio_bin)
        state = self.override or most_likely
        style = self.override or chosen
        voice_cue = None
        if audio_bin == "high":
            voice_cue = "the passenger's voice sounds tense; lead with the current safety fact"
        return {
            "state": state,
            "confidence": belief[state],
            "reason": self._reason(channels, belief, most_likely, chosen, costs, clash),
            "belief": belief,
            "prior": prior,
            "most_likely": most_likely,
            "style": style,
            "expected_costs": costs,
            "directive": style_mod.directive(style, voice_cue),
            "channels": channels,
            "observations": observations,
            "weights": weights,
            "incongruent": clash,
            "override": self.override,
            "needs_confirmation": needs_confirmation,
            "transcript": transcript,
        }

    def _reason(self, channels, belief, most_likely, chosen, costs, clash):
        parts = []
        t, a = channels["text"], channels["audio"]
        if t["label"]:
            parts.append(f"words sound {t['label']} ({t['probabilities'][t['label']]:.0%})")
        elif t.get("note"):
            parts.append(f"words not used: {t['note']}")
        if a["bin"]:
            parts.append(a["cues"][0] if a.get("cues") else f"voice sounds {VOICE_WORDS[a['bin']]}")
        elif a.get("note") and a["note"] != "typed question: no voice":
            parts.append(f"voice not used: {a['note']}")
        line = "; ".join(parts) + f" -> most likely {most_likely} ({belief[most_likely]:.0%})"
        if self.override:
            line += f"; you set {self.override}, so I'll answer that way"
        elif chosen != most_likely and chosen == "anxious":
            line += (f"; answering in the anxious style because a {belief['anxious']:.0%} chance of anxiety "
                     f"makes it the safer choice")
        elif chosen != most_likely:
            line += f"; answering in the {chosen} style, which has the lowest expected cost"
        if clash and t["label"] and a["bin"]:
            voice = "tense" if a["bin"] == "high" else "calm"
            line += f". Your words sound {t['label']} but your voice sounds {voice}"
            if chosen == "anxious" and not self.override:
                line += ", so I'll keep this short"
        return line
