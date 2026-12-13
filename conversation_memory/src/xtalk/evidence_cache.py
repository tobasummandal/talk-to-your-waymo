"""Attribution results kept on disk, so a frame is scored once across turns, runs and models.

X-CPS scores the planner's inputs with KernelSHAP for every question, which is most of an
answer's time (about 20 s on a laptop CPU). `DefaultModels.attribution` already keeps scores in
memory for one process; `CachedModels` adds a disk cache keyed by the planner's exact input
window and the attribution settings, so a follow-up about the same moment, a re-run, or the
same question under another language model reuses the scores. The key is the input itself, not
the scene name, so a what-if run on an edited scene can never hit a stale entry.

The files are pickles that only this code writes, into the git-ignored `cache/attribution/` of
this checkout; never point `cache_dir` at files from anywhere else, since loading a pickle can
run code.
"""

from __future__ import annotations

import dataclasses
import hashlib
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

from xcps.explain.methods.xcps import DefaultModels

from xtalk import config


@dataclass
class CachedModels(DefaultModels):
    cache_dir: Path = config.CACHE / "attribution"
    hits: int = 0
    misses: int = 0
    # Live demo only: on a miss, use the nearest cached frame within this many frames instead of
    # scoring a new one (3 = 0.3 s, enough for scenes precomputed every 0.5 s). 0 = exact frames,
    # as every benchmark run uses.
    snap_frames: int = 0
    last_snap: tuple[int, int] | None = None  # (frame asked, frame used) of the last snapped call
    # Seconds the last call's scores took to compute (now, or when they were cached: each entry keeps
    # its time in a `.seconds` file beside it), and whether they came from the cache. Lets the live
    # page say what precomputing saved. None for entries cached before times were kept.
    last_scored_s: float | None = None
    last_from_cache: bool = False

    def _path(self, ctx, frame, cfg) -> Path | None:
        try:
            window = ctx.planner_input(frame)
        except (IndexError, ValueError, KeyError):  # before the first or after the last frame
            return None
        digest = hashlib.sha256(pickle.dumps((window, repr(cfg)))).hexdigest()
        return Path(self.cache_dir) / f"{digest}.pkl"

    def cached_frame(self, ctx, frame, cfg=None) -> int | None:
        """The frame whose scores would be used for `frame` without scoring: itself or, with
        `snap_frames`, the nearest cached neighbour. None if scoring would be needed."""
        cfg = self.attribution_cfg if cfg is None else cfg
        for offset in range(self.snap_frames + 1):
            for candidate in ((frame,) if offset == 0 else (frame - offset, frame + offset)):
                if not 0 <= candidate < getattr(ctx, "num_frames", candidate + 1):
                    continue
                path = self._path(ctx, candidate, cfg)
                if path is not None and path.is_file():
                    return candidate
        return None

    def attribute(self, ctx, frame, cfg=None):
        cfg = self.attribution_cfg if cfg is None else cfg
        used = self.cached_frame(ctx, frame, cfg)
        if used is not None:
            self.hits += 1
            self.last_snap = (frame, used) if used != frame else None
            self.last_from_cache = True
            self.last_scored_s = self._seconds(self._path(ctx, used, cfg))
            with open(self._path(ctx, used, cfg), "rb") as file:
                result = pickle.load(file)
            # a neighbour's scores stand in for the frame asked about: X-CPS checks that the
            # attribution explains the question's frame, so it is labelled with that frame
            return result if used == frame else dataclasses.replace(result, timestamp=frame)
        path = self._path(ctx, frame, cfg)
        self.misses += 1
        self.last_snap = None
        start = time.perf_counter()
        result = super().attribute(ctx, frame, cfg)
        self.last_scored_s, self.last_from_cache = round(time.perf_counter() - start, 1), False
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as file:
            pickle.dump(result, file)
        path.with_suffix(".seconds").write_text(f"{self.last_scored_s}\n", encoding="utf-8")
        return result

    @staticmethod
    def _seconds(path: Path) -> float | None:
        try:
            return float(path.with_suffix(".seconds").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
