"""Perfect-reading ablation: the reader takes only what the question says; back-references stay with memory."""

from xtalk.oracle import perfect_reading, run_conversation


def test_perfect_reading_leaves_back_references_to_memory():
    key, sub = perfect_reading("How did agent 11 influence us at 7 seconds?", {"agent": 11, "time_s": 7.0, "category": "C"}, {11})
    assert (key.agent_explicit_id, key.timestamp, sub) == (11, 70, "AGENT_INFLUENCE")
    key, _ = perfect_reading("What was it doing then?", {"agent": 11, "time_s": 7.0, "category": "B"}, {11})
    assert (key.agent_explicit_id, key.timestamp) == (None, None)
    key, _ = perfect_reading("Why did we brake 2 seconds ago?", {"agent": None, "time_s": 5.0, "category": "C"}, set())
    assert key.timestamp is None  # relative time is the memory's job


def test_memory_alone_resolves_a_pronoun_follow_up():
    conv = {"id": "c", "scene": "red_light", "turns": [
        {"text": "How did the vehicle behind influence the car at 7 seconds?", "asked_at": 7.2,
         "gold": {"agent": 2, "time_s": 7.0, "category": "C"}},
        {"text": "What was it doing then?", "asked_at": 8.0, "gold": {"agent": 2, "time_s": 7.0, "category": "B"}}]}
    assert [r["ok"] for r in run_conversation(conv)] == [True, True]
