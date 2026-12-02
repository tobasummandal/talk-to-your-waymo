"""One spoken question, as the speech front end hands it to the emotion estimator and the
conversation layer (which builds X-CPS's Question(text=transcript, time_s=..., agent_id=...))."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class SpeechTurn:
    t_onset: float                 # drive clock at speech onset (first word), not at button release
    t_end: float                   # drive clock at the end of the last word
    transcript: str
    words: list = field(default_factory=list)   # [(word, start, end)] on the drive clock
    asr_logprob: float = 0.0       # faster-whisper segment avg_logprob (duration-weighted)
    no_speech_prob: float = 0.0
    arousal: float | None = None   # ~0..1 from the speech-emotion model; None if abstained
    arousal_z: float | None = None  # arousal minus this passenger's baseline (optional baseline mode only)
    audio_quality: float = 0.0     # 0..1 from estimated SNR and voiced duration
    passenger_id: str = "passenger"
    arousal_bin: str | None = None  # the audio channel's observation: low / mid / high, None = abstain
    audio_weight: float = 0.0       # HMM weight for the audio channel this turn
    voice_cues: list = field(default_factory=list)
    audio_abstain_reason: str | None = None
    prosody: dict = field(default_factory=dict)  # full ProsodyEstimate, for logs and the dashboard
    timings_ms: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
