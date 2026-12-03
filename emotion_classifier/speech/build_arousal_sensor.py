"""Measure the voice channel's sensor model from recordings made with speech/record_kit.py.

Optional: the shipped calm and anxious rows come from open acted corpora (speech/open_corpora.py),
because a real rider has no recordings on file. Use this tool only if someone does record voices
on the demo's own microphone; it replaces the sensor matrices of the configured backend in
saved_models/prosody_arousal/ with ones measured on those recordings (all four rows):

  baseline mode (the default)  bins from z = arousal - the speaker's mean arousal over their neutral
                               baseline sentences (confusion_matrix_baseline*.json)
  raw mode                     bins from the raw score with the config's raw_mode cutoffs
                               (confusion_matrix*.json)

Rows are the acted state (congruent and incongruent clips: the voice carries the acted state), columns
low / mid / high. Clips the channel would abstain on (too short, too noisy) are left out, as they would
be at run time. It also prints how well arousal separates anxious from calm (AUC, overall and per
speaker; the design doc's bar is 0.70) and writes a JSON report.

Run from emotion_classifier/:

    python -m speech.build_arousal_sensor recordings/*/manifest.jsonl --dry-run      # report only
    python -m speech.build_arousal_sensor recordings/*/manifest.jsonl
    python -m speech.build_arousal_sensor recordings/*/manifest.jsonl --refit-cutoffs  # also move the cutoffs
    python -m speech.build_arousal_sensor recordings/*/manifest.jsonl --backend odyssey

--refit-cutoffs sets each mode's cutoffs at the tertiles of the recorded scores (so a third of the
team's clips fall in each bin) and saves them in predictor_config.json for that backend.
"""

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "speech"

import constants  # noqa: E402
from emotion_predictor import write_confusion_matrix  # noqa: E402

from .audio import load_audio  # noqa: E402
from .prosody import DEFAULT_SENSOR_DIR, OBSERVATIONS, ProsodyEstimator, arousal_bin, mode_sensor_file  # noqa: E402

SENSOR_SETS = ("congruent", "incongruent")


def auc(pos, neg):
    """P(a random positive scores higher than a random negative), ties count half."""
    if not pos or not neg:
        return None
    pos, neg = np.asarray(pos), np.asarray(neg)
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def measure(manifests, prosody, load=None):
    """One row per clip: the manifest fields plus arousal and the abstain reason (None = usable)."""
    load = load or load_audio
    rows = []
    for manifest in manifests:
        manifest = Path(manifest)
        for line in open(manifest, encoding="utf-8"):
            item = json.loads(line)
            if item["set"] == "consent":
                continue
            m = prosody.analyze(load(manifest.parent / item["file"]))
            rows.append({**item, "arousal": m.arousal, "voiced_s": m.signal.voiced_s, "snr_db": m.signal.snr_db,
                         "abstain": prosody._abstain_reason(m)})
            print(f"  {item['speaker']:<10} {item['clip_id']:<34} arousal "
                  + (f"{m.arousal:.3f}" if m.arousal is not None else "  -  ")
                  + (f"  (skipped: {rows[-1]['abstain']})" if rows[-1]["abstain"] else ""), flush=True)
    return rows


def add_z(rows):
    """z = arousal - the speaker's mean over their baseline sentences (or over all their clips, if
    they recorded no usable baseline)."""
    by_speaker = defaultdict(list)
    for r in rows:
        if r["set"] == "baseline" and not r["abstain"]:
            by_speaker[r["speaker"]].append(r["arousal"])
    for r in rows:
        if r["arousal"] is None:
            r["z"] = None
            continue
        base = by_speaker.get(r["speaker"])
        if not base:
            base = [x["arousal"] for x in rows if x["speaker"] == r["speaker"] and x["arousal"] is not None]
        r["baseline"] = float(np.mean(base))
        r["z"] = r["arousal"] - r["baseline"]
    return rows


def tertiles(values):
    lo, hi = np.percentile(values, [100 / 3, 200 / 3])
    return {"low_below": round(float(lo), 3), "high_from": round(float(hi), 3)}


def separation(rows, key):
    usable = [r for r in rows if r["set"] in SENSOR_SETS and not r["abstain"] and r.get(key) is not None]
    out = {"all": auc([r[key] for r in usable if r["target_state"] == "anxious"],
                      [r[key] for r in usable if r["target_state"] == "calm"])}
    for spk in sorted({r["speaker"] for r in usable}):
        out[spk] = auc([r[key] for r in usable if r["speaker"] == spk and r["target_state"] == "anxious"],
                       [r[key] for r in usable if r["speaker"] == spk and r["target_state"] == "calm"])
    return out


def build(rows, config, backend, refit=False):
    """Returns {mode: (cutoffs, y_true, y_pred, n_used)} for the raw and baseline modes."""
    usable = [r for r in rows if r["set"] in SENSOR_SETS and not r["abstain"]]
    if not usable:
        raise SystemExit("No usable congruent/incongruent clips in the manifests.")
    out = {}
    for mode, key, section in (("raw", "arousal", "raw_mode"), ("baseline", "z", "baseline_mode")):
        cutoffs = config[section]["cutoffs"].get(backend) or config[section]["cutoffs"][config["backend"]]
        if refit:
            cutoffs = tertiles([r[key] for r in usable])
        y_true = [constants.EMOTION_TO_ID[r["target_state"]] for r in usable]
        y_pred = [arousal_bin(r[key], cutoffs) for r in usable]
        out[mode] = (cutoffs, y_true, y_pred, len(usable))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifests", nargs="+", type=Path)
    ap.add_argument("--backend", choices=["audeering", "odyssey"], help="default: predictor_config.json's")
    ap.add_argument("--sensor-dir", type=Path, default=DEFAULT_SENSOR_DIR)
    ap.add_argument("--refit-cutoffs", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="measure and report; write nothing")
    ap.add_argument("--report", type=Path, help="JSON report (default: next to the first manifest's folder)")
    args = ap.parse_args(argv)

    prosody = ProsodyEstimator(sensor_dir=args.sensor_dir, backend=args.backend)
    config = prosody.config
    backend = prosody.backend_name
    print(f"measuring with {backend} ...", flush=True)
    rows = add_z(measure(args.manifests, prosody))
    results = build(rows, config, backend, args.refit_cutoffs)
    speakers = sorted({r["speaker"] for r in rows})
    report = {"backend": backend, "speakers": speakers, "clips": len(rows),
              "auc_anxious_vs_calm": {"raw": separation(rows, "arousal"), "baseline_z": separation(rows, "z")},
              "modes": {}}
    for mode, (cutoffs, y_true, y_pred, n) in results.items():
        counts = np.zeros((4, 3), dtype=int)
        for t, p in zip(y_true, y_pred):
            counts[t, OBSERVATIONS.index(p)] += 1
        report["modes"][mode] = {"cutoffs": cutoffs, "n": n, "counts": counts.tolist()}
        print(f"\n{mode} mode, cutoffs {cutoffs}, {n} clips (rows: acted state; columns: low / mid / high)")
        for i in sorted(constants.ID_TO_EMOTION):
            print(f"  {constants.ID_TO_EMOTION[i]:<9} {counts[i].tolist()}")
    a = report["auc_anxious_vs_calm"]
    print(f"\nAUC anxious vs calm: raw {a['raw']['all']}, with speaker baseline {a['baseline_z']['all']} "
          "(design doc bar: 0.70)")

    report_path = args.report or Path(args.manifests[0]).parent.parent / "sensor_report.json"
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return report
    report_path.write_text(json.dumps({"rows": rows, **report}, indent=1))
    when = datetime.now(timezone.utc).date().isoformat()
    for mode, section in (("raw", "raw_mode"), ("baseline", "baseline_mode")):
        cutoffs, y_true, y_pred, n = results[mode]
        fname = mode_sensor_file(config[section], backend, config["backend"])
        write_confusion_matrix(
            args.sensor_dir, y_true, y_pred, constants.ID_TO_EMOTION, observation_names=OBSERVATIONS, filename=fname,
            metadata={"status": "MEASURED", "backend": backend, "binning": f"{mode} mode", "cutoffs": cutoffs,
                      "speakers": speakers, "sets": list(SENSOR_SETS), "measured": when,
                      "made_by": "speech/build_arousal_sensor.py"})
        print(f"wrote {args.sensor_dir / fname}")
        if args.refit_cutoffs:
            config[section]["cutoffs"][backend] = cutoffs
    if args.refit_cutoffs:
        with open(args.sensor_dir / "predictor_config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        print(f"updated cutoffs for {backend} in {args.sensor_dir / 'predictor_config.json'}")
    print(f"report: {report_path}")
    return report


if __name__ == "__main__":
    main()
