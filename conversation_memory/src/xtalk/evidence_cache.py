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

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path

from xcps.explain.methods.xcps import DefaultModels

from xtalk import config


@dataclass
class CachedModels(DefaultModels):
    cache_dir: Path = config.CACHE / "attribution"
    hits: int = 0
    misses: int = 0

    def attribute(self, ctx, frame, cfg=None):
        cfg = self.attribution_cfg if cfg is None else cfg
        window = ctx.planner_input(frame)
        digest = hashlib.sha256(pickle.dumps((window, repr(cfg)))).hexdigest()
        path = Path(self.cache_dir) / f"{digest}.pkl"
        if path.is_file():
            self.hits += 1
            with open(path, "rb") as file:
                return pickle.load(file)
        self.misses += 1
        result = super().attribute(ctx, frame, cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as file:
            pickle.dump(result, file)
        return result
