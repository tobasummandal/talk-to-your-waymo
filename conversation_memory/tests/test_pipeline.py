"""Snapshots, metrics, the judge parser, and one conversation end to end (offline model)."""

import json

import pytest
from xcps import paths
from xcps.explain.attribution.planner_shap import AttributionConfig
from xcps.explain.context import open_context

from xtalk import config, metrics
from xtalk.evidence_cache import CachedModels
from xtalk.judge import parse_verdict
from xtalk.memory import snapshot as snap
from xtalk.offline import OfflineLLM
from xtalk.runner import open_scene, run_conversation

FAST = AttributionConfig(seed=0, nsamples=64, background_size=16, variance_top=100,
                         sensitivity_top=30, top_k=10)


@pytest.fixture(scope="module")
def red_light():
    return open_context(paths.data_dir() / "scenes" / "red_light", "default",
                        paths.outputs_dir() / "red_light")


def test_snapshot_sees_the_light_turn_red(red_light):
    before, after = snap.take(red_light, 20), snap.take(red_light, 40)
    assert before.light != "red" and after.light == "red"
    assert "traffic light is now red" in snap.update_message(before, after)
    assert after.agents[2].side.startswith("behind")


def test_snapshot_keeps_the_nearest_and_the_mentioned():
    ctx = open_context(paths.data_dir() / "scenes" / "multi_vehicle", "default",
                       paths.outputs_dir() / "multi_vehicle")
    crowded = snap.take(ctx, 20)  # 12 road users in view, agent 12 at 66 m
    assert len(crowded.agents) == snap.MAX_NEARBY and 12 not in crowded.agents
    assert max(v.distance_m for v in crowded.agents.values()) <= snap.NEARBY_M
    assert 12 in snap.take(ctx, 20, keep={12}).agents  # mentioned earlier: kept however far


def test_timeline_has_the_light_change(red_light):
    events = snap.timeline(red_light)
    assert any("traffic light is now red" in e["event"] and e["frame"] in (30, 35) for e in events)


def test_metrics_score_grounding_and_repetition():
    rows = [
        {"model": "m", "variant": "v", "repeat": 0, "conversation": "c", "turn": t,
         "gold_agent": 2, "gold_time_s": 7.0, "gold_category": "C", "used_agent": agent,
         "used_frame": frame, "used_category": "C", "status": "ok", "answer": answer,
         "latency_s": 1.0, "prompt_tokens": 10, "cost_usd": 0.01}
        for t, agent, frame, answer in [(0, 2, 70, "Agent 2 slowed"), (1, 2, 71, "Agent 2 slowed"),
                                        (2, None, 90, "the ego kept speed")]
    ]
    scored = metrics.score(rows)
    assert [r["grounded_ok"] for r in scored] == [True, True, False]
    assert scored[1]["repetition"] == 1.0
    table = metrics.summarize(scored)
    assert table[0]["turns"] == 2 and table[0]["grounded_ok"] == 50.0


def test_judge_verdict_parser():
    verdict = parse_verdict('Sure: {"on_target": true, "contradicts_earlier": false, '
                            '"helpfulness": 4, "reason": "ok"}')
    assert verdict == {"on_target": True, "contradicts_earlier": False, "helpfulness": 4,
                       "reason": "ok"}
    assert "error" in parse_verdict("no json here")


@pytest.mark.slow
def test_one_conversation_end_to_end(tmp_path):
    with open(config.ROOT / "benchmarks" / "conversations.json", encoding="utf-8") as file:
        conv = next(c for c in json.load(file)["conversations"] if c["id"] == "cv_why_not")
    models = CachedModels.load(FAST)
    models.cache_dir = tmp_path / "attribution"
    scene = open_scene("crossing_vehicle", models, log=lambda _m: None)
    rows = run_conversation(conv, "memory", scene, OfflineLLM(), models, model_key="offline")
    assert [r["status"] for r in rows] == ["ok"] * len(conv["turns"])
    scored = metrics.score(rows)
    assert all(r["grounded_ok"] for r in scored), [(r["text"], r["resolution"]) for r in scored]
    assert rows[2]["resolution"]["elliptical"]  # "And agent 11?"
    assert rows[1]["context"]["recent_turns"][0]["question"] == conv["turns"][0]["text"]
