"""Speech recogniser for push-to-talk questions: local faster-whisper (MIT), int8 on the CPU or another
ctranslate2 device (e.g. "mps", the Apple GPU).

The model weights (Systran/faster-whisper-<size>, MIT) are downloaded on first use into the
Hugging Face cache (set HF_HOME to choose where); nothing is stored in this repository.
"""

from dataclasses import dataclass, field

import numpy as np

# Biases the recogniser toward this domain's words and spellings (e.g. "braking", not "breaking",
# a homophone the design doc's round-trip test hit). Kept short: Whisper copies a long prompt's style.
DRIVING_PROMPT = (
    "A passenger asks the self-driving car about its driving: braking, lane changes, merging, "
    "the car ahead, a cut-in, pedestrians, cyclists, traffic lights, the intersection, "
    "construction cones and the on-ramp."
)

DEFAULT_MODEL_SIZE = "small.en"

# Below / above these a transcript is not trusted (Whisper's own no-speech rule needs both at once).
MIN_ASR_LOGPROB = -1.0
MAX_NO_SPEECH_PROB = 0.6

# With word timestamps on, the tiny/base models add hallucinated words after the question when given
# any initial prompt ("... No rush. brush.", "... instead of the front? The main event."; 6 of 6 TTS
# test clips with base.en, none with small.en). So by default the prompt is used from small up only.
_NO_PROMPT_SIZES = ("tiny", "base")


def default_prompt(model_size):
    name = str(model_size).split("/")[-1].replace("faster-whisper-", "")
    return None if name.split(".")[0].split("-")[0] in _NO_PROMPT_SIZES else DRIVING_PROMPT


@dataclass
class Transcript:
    text: str
    words: list = field(default_factory=list)   # [(word, start_s, end_s)] relative to the clip start
    avg_logprob: float = 0.0                    # duration-weighted mean of the segments' avg_logprob
    no_speech_prob: float = 0.0                 # duration-weighted mean of the segments' no_speech_prob

    def trusted(self, min_logprob=MIN_ASR_LOGPROB, max_no_speech_prob=MAX_NO_SPEECH_PROB):
        return self.avg_logprob >= min_logprob and self.no_speech_prob <= max_no_speech_prob

    @property
    def speech_onset_s(self):
        return self.words[0][1] if self.words else None


class Transcriber:
    """faster-whisper with word timestamps, Silero VAD and a driving-vocabulary initial prompt.

        transcriber = Transcriber()                  # small.en, int8, CPU
        t = transcriber.transcribe(pcm16k)           # Transcript(text, words, avg_logprob, no_speech_prob)

    initial_prompt: "auto" (DRIVING_PROMPT for small and larger models, none for tiny/base), a string,
    or None.
    model_size: any faster-whisper size ("base.en" answers in ~0.4 s on a laptop CPU, "small.en" in
    ~1.3 s with half the word errors; design doc section 5.3).
    device: "cpu" (default), or another ctranslate2 device such as "mps" (Apple GPU: small.en in
    ~0.5 s with the same transcripts) or "cuda". If that device cannot load the model, or later fails
    to transcribe, the recogniser falls back to the CPU and says why in `device_note`; `device` is the
    one in use.
    """

    def __init__(self, model_size=DEFAULT_MODEL_SIZE, device="cpu", compute_type="int8", cpu_threads=4,
                 beam_size=1, vad_filter=True, initial_prompt="auto", download_root=None):
        self.model_size = model_size
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.initial_prompt = default_prompt(model_size) if initial_prompt == "auto" else initial_prompt
        self.requested_device = device
        self.device_note = None
        self._load_args = {"compute_type": compute_type, "cpu_threads": cpu_threads, "download_root": download_root}
        try:
            self.model = self._load(device)
            self.device = device
        except Exception as e:  # e.g. a ctranslate2 build without that device
            if device == "cpu":
                raise
            self._fall_back_to_cpu(f"{device} could not load the model ({type(e).__name__}: {e})")

    def _load(self, device):
        from faster_whisper import WhisperModel

        return WhisperModel(self.model_size, device=device, **self._load_args)

    def _fall_back_to_cpu(self, why):
        self.model = self._load("cpu")
        self.device = "cpu"
        self.device_note = f"{why}; using the CPU"

    def transcribe(self, pcm16k, vad_filter=None):
        """vad_filter: None uses the instance's setting; False transcribes the whole clip (the
        pipeline's second pass on a loud clip in which the VAD heard no speech)."""
        try:
            return self._transcribe(pcm16k, vad_filter)
        except Exception as e:
            if self.device == "cpu":
                raise
            self._fall_back_to_cpu(f"{self.device} failed while transcribing ({type(e).__name__}: {e})")
            return self._transcribe(pcm16k, vad_filter)

    def _transcribe(self, pcm16k, vad_filter):
        segments, _ = self.model.transcribe(
            np.asarray(pcm16k, dtype=np.float32),
            language="en",
            beam_size=self.beam_size,
            word_timestamps=True,
            vad_filter=self.vad_filter if vad_filter is None else vad_filter,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt,
        )
        segments = list(segments)
        words, texts, weighted_lp, weighted_ns, total = [], [], 0.0, 0.0, 0.0
        for seg in segments:
            texts.append(seg.text.strip())
            dur = max(seg.end - seg.start, 1e-3)
            weighted_lp += seg.avg_logprob * dur
            weighted_ns += seg.no_speech_prob * dur
            total += dur
            words += [(w.word.strip(), float(w.start), float(w.end)) for w in (seg.words or [])]
        if not total:
            return Transcript("", [], float("-inf"), 1.0)
        return Transcript(" ".join(t for t in texts if t), words, weighted_lp / total, weighted_ns / total)
