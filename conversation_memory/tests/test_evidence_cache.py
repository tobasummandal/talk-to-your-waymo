"""CachedModels: exact frames by default, nearest precomputed frame when snapping is on."""

import pickle
from types import SimpleNamespace

from xcps.explain.attribution.planner_shap import PlannerAttribution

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
    store(m, ctx, 20, PlannerAttribution({}, (20,), 20))
    store(m, ctx, 25, PlannerAttribution({}, (25,), 25))
    assert m.cached_frame(ctx, 22) == 20 and m.cached_frame(ctx, 23) == 25
    assert m.attribute(ctx, 23).slot_agent_ids == (25,) and m.last_snap == (23, 25)
    assert m.cached_frame(ctx, 29) is None  # more than 0.3 s from both


def test_a_snapped_attribution_is_labelled_with_the_frame_asked_about(tmp_path):
    # live demo (PR #4): scores precomputed at 245, question at 246 -> X-CPS raised
    # "the attribution explains frame 245, but the question is about frame 246"
    m, ctx = models(tmp_path, snap=3), Ctx()
    ctx.num_frames = 300
    scores = PlannerAttribution({}, (7, None), 245)
    store(m, ctx, 245, scores)
    got = m.attribute(ctx, 246)
    assert got.timestamp == 246 and got.slot_agent_ids == (7, None) and m.last_snap == (246, 245)
    assert m.attribute(ctx, 245).timestamp == 245


def test_scoring_time_is_kept_with_the_entry(tmp_path, monkeypatch):
    # the live page says what precomputing saved: a miss records how long scoring took, a later hit
    # (or a snapped neighbour) reports that time as precomputed
    import xtalk.evidence_cache as ec

    m, ctx = models(tmp_path, snap=3), Ctx()
    monkeypatch.setattr(ec.DefaultModels, "attribute", lambda self, c, frame, cfg=None: PlannerAttribution({}, (frame,), frame))
    m.attribute(ctx, 20)
    assert m.last_from_cache is False and m.last_scored_s is not None
    seconds = m.last_scored_s
    m.attribute(ctx, 21)  # snapped to 20
    assert m.last_from_cache is True and m.last_scored_s == seconds
    store(m, ctx, 40, PlannerAttribution({}, (40,), 40))  # cached before times were kept
    m.attribute(ctx, 40)
    assert m.last_from_cache is True and m.last_scored_s is None
