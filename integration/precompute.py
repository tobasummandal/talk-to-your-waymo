"""Score every moment of a scene ahead of a demo, so live answers skip attribution.

Attribution (KernelSHAP over the planner) is most of an answer's wait: about 24 s for a moment not
seen before, against ~1 s when cached. The cache (`conversation_memory/cache/attribution/`) is keyed
by the planner's input, so whatever is computed here is reused by `Session`, `xtalk run` and
`xtalk chat`.

    ../xcps-shared/.venv/bin/python -m integration.precompute --scene red_light            # every frame
    ../xcps-shared/.venv/bin/python -m integration.precompute --scene nu_01 --step 5       # every 0.5 s
    ../xcps-shared/.venv/bin/python -m integration.precompute --scene nu_01 \
        --frames-from conversation_memory/benchmarks/long_drives.json      # only what a benchmark asks about

Runs on several processes; frames already cached are skipped.
"""

from __future__ import annotations

import argparse
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")  # inherited by the worker processes
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import integration.session  # noqa: F401  (puts the project folders on sys.path)


def _work(scene: str, frames: list[int], threads: int = 1) -> tuple[int, int, list[str]]:
    # Threads per process: with PyTorch's default (one thread per core) in every worker, six
    # workers ran ~48 threads on 8 cores and each got half a core. Use --workers 1 --threads N.
    import torch

    torch.set_num_threads(threads)
    from xtalk.evidence_cache import CachedModels
    from xtalk.runner import open_scene

    models = CachedModels.load(None)
    ctx = open_scene(scene, models, log=lambda _m: None).ctx
    errors = []
    for frame in frames:
        try:
            models.attribute(ctx, frame)
        except Exception as err:  # noqa: BLE001 - a frame without a planner window, for example
            errors.append(f"frame {frame}: {err}")
    return models.hits, models.misses, errors


def _benchmark_frames(scene: str, paths: list[str], num_frames: int) -> list[int]:
    """The moments a benchmark's turns on `scene` are asked at and about (each +-1 frame is close
    enough for scoring, but the system may land on either, so both neighbours are included)."""
    import json

    wanted = set()
    for path in paths:
        with open(path, encoding="utf-8") as file:
            for conv in json.load(file)["conversations"]:
                if conv["scene"] != scene:
                    continue
                for turn in conv["turns"]:
                    for t in (turn.get("asked_at"), turn.get("gold", {}).get("time_s")):
                        if t is not None:
                            wanted.add(round(float(t) * 10))
    return sorted(f for f in wanted if 0 <= f < num_frames)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", required=True)
    parser.add_argument("--step", type=int, default=1, help="frames between scored moments (1 = 0.1 s)")
    parser.add_argument("--frames-from", nargs="+", default=[],
                        help="conversation files: score only the moments their turns ask at or about")
    parser.add_argument("--workers", type=int, default=1,
                        help="each worker holds the models (~1 GB); keep 1 on an 8 GB machine")
    parser.add_argument("--threads", type=int, default=1,
                        help="PyTorch threads per worker: same memory, faster (4 on a 4+ core laptop)")
    args = parser.parse_args(argv)

    from xtalk.evidence_cache import CachedModels
    from xtalk.runner import open_scene

    ctx = open_scene(args.scene, CachedModels.load(None), log=print).ctx
    frames = list(range(0, ctx.num_frames, args.step))
    if args.frames_from:
        frames = _benchmark_frames(args.scene, args.frames_from, ctx.num_frames)
    chunks = [frames[i::args.workers] for i in range(args.workers)]
    start, hits, misses = time.time(), 0, 0
    print(f"{args.scene}: {len(frames)} moments on {args.workers} processes x {args.threads} threads")
    with ProcessPoolExecutor(args.workers) as pool:
        for done in as_completed([pool.submit(_work, args.scene, c, args.threads) for c in chunks if c]):
            h, m, errors = done.result()
            hits, misses = hits + h, misses + m
            for line in errors[:3]:
                print("  skipped", line)
            print(f"  a worker finished: {h} already cached, {m} computed ({time.time() - start:.0f} s)")
    print(f"done: {misses} computed, {hits} already cached, {time.time() - start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
