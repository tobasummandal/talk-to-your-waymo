"""Audio clip -> SpeechTurn: the recogniser and the arousal model run side by side (on the CPU, or
the recogniser on the Apple GPU with asr_device="mps")."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from .prosody import ProsodyEstimator
from .transcriber import DEFAULT_MODEL_SIZE, Transcriber
from .turn import SpeechTurn


class SpeechPipeline:
    """Loads the speech recogniser and (unless audio=False) the arousal model once, then turns clips
    into SpeechTurns:

        pipeline = SpeechPipeline()                         # small.en + audeering, rider-baseline mode
        turn = pipeline.process(pcm16k, passenger_id="p1", t_start=12.0)

    t_start is the drive clock when the clip starts, so the turn's word times and t_onset are on the
    drive clock (the conversation layer grounds "that car" at the time of the words, not of the
    button release).
    """

    def __init__(self, asr_model=DEFAULT_MODEL_SIZE, arousal_backend=None, baseline=None, audio=True,
                 sensor_dir=None, cpu_threads=4, transcriber=None, prosody=None, asr_device="cpu"):
        """asr_device: the recogniser's ctranslate2 device ("cpu", or "mps" for the Apple GPU); it
        falls back to the CPU on its own if that device fails (Transcriber.device_note says why)."""
        self.load_ms = {}
        t = time.perf_counter()
        self.transcriber = transcriber or Transcriber(asr_model, device=asr_device, cpu_threads=cpu_threads)
        self.load_ms["asr"] = (time.perf_counter() - t) * 1000
        self.prosody = prosody
        if audio and prosody is None:
            t = time.perf_counter()
            kwargs = {"sensor_dir": sensor_dir} if sensor_dir else {}
            self.prosody = ProsodyEstimator(backend=arousal_backend, baseline=baseline, cpu_threads=cpu_threads, **kwargs)
            self.load_ms["arousal"] = (time.perf_counter() - t) * 1000
        self._pool = ThreadPoolExecutor(max_workers=2)

    def process(self, pcm16k, passenger_id="passenger", t_start=0.0):
        timings = {}

        def timed(name, fn, *args):
            t = time.perf_counter()
            out = fn(*args)
            timings[name] = round((time.perf_counter() - t) * 1000, 1)
            return out

        t0 = time.perf_counter()
        asr_future = self._pool.submit(timed, "asr", self.transcriber.transcribe, pcm16k)
        audio_future = self._pool.submit(timed, "arousal_and_cues", self.prosody.analyze, pcm16k) if self.prosody else None
        transcript = asr_future.result()
        measurement = audio_future.result() if audio_future else None
        timings["asr_parallel_with_arousal"] = round((time.perf_counter() - t0) * 1000, 1)
        heard = transcript.words
        if measurement is not None and measurement.speech_found_by == "loudness":
            if not transcript.words and self.prosody._abstain_reason(measurement) is None:
                transcript = timed("asr_without_vad", self.transcriber.transcribe, pcm16k, False)
            heard = transcript.words if transcript.trusted() else []

        words = [(w, t_start + s, t_start + e) for w, s, e in transcript.words]
        turn = SpeechTurn(
            t_onset=words[0][1] if words else t_start,
            t_end=words[-1][2] if words else t_start + len(pcm16k) / 16000,
            transcript=transcript.text,
            words=words,
            asr_logprob=transcript.avg_logprob,
            no_speech_prob=transcript.no_speech_prob,
            passenger_id=passenger_id,
            timings_ms=timings,
        )
        if measurement is not None:
            est = timed("arousal_binning", self.prosody.score, measurement, passenger_id, heard)
            turn.arousal = est.arousal
            turn.arousal_z = est.arousal_z
            turn.audio_quality = est.audio_quality
            turn.arousal_bin = est.bin
            turn.audio_weight = est.weight
            turn.voice_cues = list(est.cues)
            turn.audio_abstain_reason = est.abstain_reason
            turn.prosody = est.to_dict()
        else:
            turn.audio_abstain_reason = "voice channel switched off"
        return turn
