"""Audio helpers shared by the speech front end: loading, voice activity, signal quality.

Everything works on mono float32 PCM at 16 kHz ("pcm16k"), the rate both the speech recogniser and
the speech-emotion models expect. Audio is processed in memory; nothing here writes it to disk.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000


def load_audio(source, sampling_rate=SAMPLE_RATE):
    """Decode a file path, bytes or file-like object to mono float32 PCM at `sampling_rate`.

    WAV, FLAC, OGG and AIFF are read with soundfile; anything else (WebM/Opus from a browser's
    MediaRecorder, MP3, M4A) with PyAV, which faster-whisper already depends on, so no ffmpeg binary
    is needed.
    """
    import soundfile as sf

    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif hasattr(source, "read"):
        data = source.read()
    else:
        with open(source, "rb") as f:
            data = f.read()
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, TypeError):
        x, sr = _decode_with_av(data)
    return to_pcm16k(x, sr) if sampling_rate == SAMPLE_RATE else _resample(x, sr, sampling_rate)


def _decode_with_av(data):
    import av

    chunks, rate = [], None
    with av.open(io.BytesIO(data), mode="r") as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=stream.rate or 48000)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                rate = out.sample_rate
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("No audio could be decoded from the upload.")
    return np.concatenate(chunks).astype(np.float32)[:, None], rate


def _resample(x, sr, target):
    from math import gcd

    from scipy.signal import resample_poly

    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != target:
        g = gcd(int(sr), int(target))
        x = resample_poly(x, int(target) // g, int(sr) // g)
    return np.asarray(x, dtype=np.float32)


def to_pcm16k(audio, sample_rate):
    """Resample an in-memory signal (any rate, mono or (n, channels)) to mono float32 at 16 kHz."""
    return _resample(audio, sample_rate, SAMPLE_RATE)


def write_wav(path, pcm16k, sample_rate=SAMPLE_RATE):
    """Save PCM as 16-bit WAV (used by the recording kit and the round-trip evaluation)."""
    import soundfile as sf

    sf.write(str(path), np.asarray(pcm16k, dtype=np.float32), sample_rate, subtype="PCM_16")


def speech_segments(pcm16k, min_silence_ms=300, speech_pad_ms=100, threshold=0.5):
    """Silero VAD (bundled with faster-whisper; MIT): [(start_s, end_s), ...] of speech in the clip."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(threshold=threshold, min_silence_duration_ms=min_silence_ms,
                         speech_pad_ms=speech_pad_ms)
    stamps = get_speech_timestamps(np.asarray(pcm16k, dtype=np.float32), options)
    return [(s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE) for s in stamps]


def loud_segments(pcm16k, min_dbfs=-30.0, min_total_s=0.3, frame_ms=30, hop_ms=10, max_gap_ms=300):
    """Energy fallback for speech_segments: [(start_s, end_s), ...] of clearly loud stretches.

    Silero VAD can find no speech at all in shouted or screamed speech (on RAVDESS it misses some
    strong-intensity fear and anger clips entirely). A 30 ms frame counts as loud when its RMS is at
    least `min_dbfs` (-30 dBFS: shouting level, far above quiet or normal speech at a distance);
    loud frames closer than `max_gap_ms` are merged. Returns [] unless the loud frames add up to
    `min_total_s`, so a click or a single bump is not taken for speech. Steady loud noise still
    fails the channel's signal-to-noise check. The live pipeline also needs recognised words before
    it uses a clip found this way (ProsodyEstimator.score); since the recogniser's own VAD is the same
    Silero model and usually drops such a clip too, SpeechPipeline.process transcribes it again
    without that VAD when the first pass heard no words. Words from a transcript the estimator would
    not trust (no-speech probability above 0.6 or log-probability below -1) do not count.
    """
    x = np.asarray(pcm16k, dtype=np.float64)
    frame, hop = SAMPLE_RATE * frame_ms // 1000, SAMPLE_RATE * hop_ms // 1000
    if len(x) < frame:
        return []
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    db = 10 * np.log10(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    loud = db >= min_dbfs
    if loud.sum() * hop / SAMPLE_RATE < min_total_s:
        return []
    segments, start, last = [], None, None
    for i in np.flatnonzero(loud):
        t0, t1 = i * hop / SAMPLE_RATE, (i * hop + frame) / SAMPLE_RATE
        if start is not None and t0 - last <= max_gap_ms / 1000:
            last = t1
            continue
        if start is not None:
            segments.append((start, last))
        start, last = t0, t1
    segments.append((start, last))
    return [(round(float(s), 3), round(float(e), 3)) for s, e in segments]


@dataclass
class SignalQuality:
    duration_s: float
    voiced_s: float          # total speech time found by the VAD (or the loudness fallback)
    snr_db: float | None     # speech power over background power; None if it can't be estimated
    quality: float           # 0..1, from voiced duration and SNR (1 = long, clean speech)
    speech_start_s: float | None
    speech_end_s: float | None


def signal_quality(pcm16k, segments, full_voiced_s=1.5, snr_floor_db=0.0, snr_good_db=20.0):
    """Estimate how usable a clip is for the voice channel.

    SNR compares the mean power inside the VAD's speech segments with the mean power outside them.
    A push-to-talk clip may have almost no silence around the speech; then the background level is
    taken as the quietest 10% of 20 ms frames inside the speech, which is a rough floor.
    """
    x = np.asarray(pcm16k, dtype=np.float64)
    duration = len(x) / SAMPLE_RATE
    voiced = sum(e - s for s, e in segments)
    if not segments or not len(x):
        return SignalQuality(duration, 0.0, None, 0.0, None, None)

    mask = np.zeros(len(x), dtype=bool)
    for s, e in segments:
        mask[int(s * SAMPLE_RATE):int(e * SAMPLE_RATE)] = True
    speech_power = float(np.mean(x[mask] ** 2)) if mask.any() else 0.0
    if (~mask).sum() >= 0.1 * SAMPLE_RATE:
        noise_power = float(np.mean(x[~mask] ** 2))
    else:
        frame = SAMPLE_RATE // 50
        frames = x[mask][: (mask.sum() // frame) * frame].reshape(-1, frame)
        noise_power = float(np.percentile(np.mean(frames ** 2, axis=1), 10)) if len(frames) else 0.0
    if speech_power <= 0:
        snr = None
    elif noise_power <= 1e-12:
        snr = 60.0
    else:
        snr = float(10 * np.log10(max(speech_power - noise_power, 1e-12) / noise_power))

    length_term = min(1.0, voiced / full_voiced_s)
    snr_term = 0.0 if snr is None else float(np.clip((snr - snr_floor_db) / (snr_good_db - snr_floor_db), 0, 1))
    return SignalQuality(duration, voiced, snr, length_term * snr_term, segments[0][0], segments[-1][1])


def trim_to_speech(pcm16k, segments, pad_s=0.2):
    """The clip from just before the first speech to just after the last (the whole clip if no speech)."""
    if not segments:
        return np.asarray(pcm16k, dtype=np.float32)
    start = max(0, int((segments[0][0] - pad_s) * SAMPLE_RATE))
    end = min(len(pcm16k), int((segments[-1][1] + pad_s) * SAMPLE_RATE))
    return np.asarray(pcm16k[start:end], dtype=np.float32)
