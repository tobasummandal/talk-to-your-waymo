"""Turn spoken questions (audio files) into turn records: transcript, both channel observations,
the fused HMM belief and the chosen answer style, with per-stage latency.

Each file is one question, in ride order, from one passenger. By default the voice channel compares
the rider with their own first questions (baseline mode); the first question counts at half weight
against a population mean. Run from emotion_classifier/:

    python -m speech.cli question1.wav question2.wav
    python -m speech.cli clip.wav --asr-model base.en --arousal-backend odyssey --json turns.jsonl
    python -m speech.cli q1.wav q2.wav --raw                  # fixed raw cutoffs instead of the rider baseline

Models download on first use into the Hugging Face cache (HF_HOME). Audio stays in memory.
"""

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python speech/cli.py` as well as `python -m speech.cli`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "speech"

from . import style as style_mod  # noqa: E402
from .audio import load_audio  # noqa: E402
from .estimator import DEFAULT_TEXT_MODEL, EmotionEstimator  # noqa: E402
from .pipeline import SpeechPipeline  # noqa: E402
from .transcriber import DEFAULT_MODEL_SIZE  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="+", help="audio files, one question each, in order")
    p.add_argument("--passenger", default="passenger", help="passenger id (keys the rider's voice baseline)")
    p.add_argument("--asr-model", default=DEFAULT_MODEL_SIZE, help="faster-whisper size (default %(default)s)")
    p.add_argument("--arousal-backend", choices=["audeering", "odyssey"], default=None,
                   help="speech-emotion model for the voice channel (default: predictor_config.json's)")
    p.add_argument("--no-audio", action="store_true", help="transcript only: switch the voice channel off")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--raw", dest="baseline", action="store_false", default=None,
                      help="raw mode: fixed cutoffs on the raw arousal score, no per-rider baseline")
    mode.add_argument("--baseline", dest="baseline", action="store_true", default=None,
                      help="baseline mode (the default unless predictor_config.json says otherwise): compare "
                           "the rider's voice with their own first questions")
    p.add_argument("--calibrate", nargs="*", default=[], metavar="AUDIO",
                   help="optional, baseline mode: neutral recordings that set the passenger's baseline before "
                        "their first question (normally the first questions set it)")
    p.add_argument("--text-model", default=str(DEFAULT_TEXT_MODEL), help="classifier folder (default %(default)s)")
    p.add_argument("--audio-weight", type=float, default=1.0, help="scales the voice channel's HMM weight")
    p.add_argument("--anxious-miss-cost", type=float, default=5.0,
                   help="cost of answering an anxious passenger in another style (others cost 1)")
    p.add_argument("--override", choices=style_mod.EMOTIONS, help="pin the passenger's state from the start")
    p.add_argument("--json", type=Path, help="append one JSON record per turn to this file")
    p.add_argument("--threads", type=int, default=4, help="CPU threads per model")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    t = time.perf_counter()
    pipeline = SpeechPipeline(asr_model=args.asr_model, arousal_backend=args.arousal_backend,
                              baseline=args.baseline, audio=not args.no_audio, cpu_threads=args.threads)
    if args.calibrate and not (pipeline.prosody and pipeline.prosody.baseline_enabled):
        raise SystemExit("--calibrate only works in baseline mode (not with --raw or --no-audio).")
    audio_sensor = pipeline.prosody.sensor_file if pipeline.prosody else None
    estimator = EmotionEstimator(args.text_model, audio_sensor=audio_sensor, audio_weight=args.audio_weight,
                                 cost=style_mod.asymmetric_cost(args.anxious_miss_cost))
    load_ms = {**pipeline.load_ms, "total": round((time.perf_counter() - t) * 1000, 1)}
    print(f"loaded in {load_ms['total'] / 1000:.1f} s: ASR {args.asr_model}, text model {Path(args.text_model).name}"
          + (f", voice {pipeline.prosody.backend_name} ({pipeline.prosody.mode} mode)" if pipeline.prosody else ", no voice"),
          file=sys.stderr)
    if pipeline.prosody and not pipeline.prosody.sensor_matches_backend():
        print(f"WARNING: {pipeline.prosody.sensor_file.name} was not made for the {pipeline.prosody.backend_name} "
              "backend; rebuild it with speech.build_arousal_sensor.", file=sys.stderr)
    if pipeline.prosody:
        note = sensor_note(estimator.audio_sensor_status)
        if note:
            print(f"NOTE: {note}", file=sys.stderr)

    if args.calibrate:
        base = pipeline.prosody.calibrate(args.passenger, [load_audio(f) for f in args.calibrate])
        print(f"baseline for {args.passenger}: arousal {base}", file=sys.stderr)
    if args.override:
        estimator.set_override(args.override)

    out = open(args.json, "a", encoding="utf-8") if args.json else None
    clock = 0.0
    try:
        for i, path in enumerate(args.audio, 1):
            pcm = load_audio(path)
            t_turn = time.perf_counter()
            turn = pipeline.process(pcm, passenger_id=args.passenger, t_start=clock)
            t = time.perf_counter()
            result = estimator.observe_speech(turn)
            turn.timings_ms["text_classifier_hmm_style"] = round((time.perf_counter() - t) * 1000, 1)
            turn.timings_ms["turn_total"] = round((time.perf_counter() - t_turn) * 1000, 1)
            clock += len(pcm) / 16000 + 1.0
            record = {"turn": i, "file": str(path), "audio_s": round(len(pcm) / 16000, 2),
                      "speech_turn": turn.to_dict(), "estimate": result,
                      "asr_model": args.asr_model, "text_model": Path(args.text_model).name,
                      "voice": None if not pipeline.prosody else {
                          "backend": pipeline.prosody.backend_name, "mode": pipeline.prosody.mode,
                          "sensor_status": estimator.audio_sensor_status},
                      "load_ms": load_ms if i == 1 else None}
            print_turn(record)
            if out:
                out.write(json.dumps(record) + "\n")
                out.flush()
    finally:
        if out:
            out.close()


def sensor_note(status):
    """What the CLI says about the voice channel's sensor model, by its status."""
    if status == "ASSUMED":
        return ("the voice channel's sensor model is an ASSUMED placeholder (hand-set, not measured); "
                "python -m speech.open_corpora --write measures it on open acted corpora.")
    if status == "MEASURED_ACTED":
        return ("the voice channel's calm and anxious rows were measured on acted studio speech (RAVDESS, "
                "CREMA-D, JL-Corpus), an upper bound for real riders; its curious and confused rows are assumed.")
    return None


def print_turn(r):
    e, turn = r["estimate"], r["speech_turn"]
    tc, ac = e["channels"]["text"], e["channels"]["audio"]
    belief = "  ".join(f"{k} {v:.2f}" for k, v in e["belief"].items())
    text = f"{tc['label']} (sensor: {tc['sensor']})" if tc["label"] else f"abstained: {tc['note']}"
    if ac["bin"]:
        z = f", z {ac['arousal_z']:+.2f}" if ac.get("arousal_z") is not None else ""
        audio = f"{ac['bin']} (arousal {ac['arousal']:.2f}{z}, weight {ac['weight']:g})"
    else:
        audio = f"abstained: {ac['note']}"
    print(f"\n[{r['turn']}] {r['file']}  ({r['audio_s']} s)")
    print(f"  heard:    {turn['transcript']!r}  (logprob {turn['asr_logprob']:.2f})")
    print(f"  text:     {text}")
    print(f"  voice:    {audio}")
    for cue in ac.get("cues") or []:
        print(f"            - {cue}")
    print(f"  belief:   {belief}  -> {e['most_likely']}")
    print(f"  style:    {e['style']}" + ("  (words and voice disagree)" if e["incongruent"] else ""))
    print(f"  reason:   {e['reason']}")
    print("  latency:  " + "  ".join(f"{k} {v:.0f} ms" for k, v in turn["timings_ms"].items()))


if __name__ == "__main__":
    main()
