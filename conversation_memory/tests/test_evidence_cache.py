"""CachedModels: exact frames by default, nearest precomputed frame when snapping is on."""

import pickle
from types import SimpleNamespace

from xtalk.evidence_cache import CachedModels


class Ctx:
    num_frames = 50

    def planner_input(self, frame):
        return ("window", frame)


def models(tmp_path, snap=0):
    m = CachedModels.__new__(CachedModels)  # no planner loaded: only the cache is tested
    m.cache_dir, m.hits, m.misses, m.snap_frames, m.last_snap = tmp_path, 0, 0, snap, None
    m.attribution_cfg = SimpleNamespace(name="cfg")
    return m


def store(m, ctx, frame, value):
    path = m._path(ctx, frame, m.attribution_cfg)
    path.write_bytes(pickle.dumps(value))


def test_exact_frame_only_by_default(tmp_path):
    m, ctx = models(tmp_path), Ctx()
    store(m, ctx, 20, "scores@20")
    assert m.cached_frame(ctx, 20) == 20 and m.cached_frame(ctx, 21) is None


def test_snapping_uses_the_nearest_cached_frame(tmp_path):
    m, ctx = models(tmp_path, snap=3), Ctx()
    store(m, ctx, 20, "scores@20")
    store(m, ctx, 25, "scores@25")
    assert m.cached_frame(ctx, 22) == 20 and m.cached_frame(ctx, 23) == 25
    assert m.attribute(ctx, 23) == "scores@25" and m.last_snap == (23, 25)
    assert m.cached_frame(ctx, 29) is None  # more than 0.3 s from both
