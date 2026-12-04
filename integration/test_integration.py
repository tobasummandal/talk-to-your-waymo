"""The parts working together, offline (no API key): emotion -> memory -> X-CPS -> styled prompt.

    ../xcps-shared/.venv/bin/python -m pytest integration
"""

import pytest

from integration.session import Session
from integration.styled_llm import StyledClient, system_message


class Recorder:
    """Wraps the offline model and keeps every message list it is sent."""

    def __init__(self):
        from xtalk.offline import OfflineLLM

        self.inner, self.sent = OfflineLLM(), []

    def complete(self, messages, **kw):
        self.sent.append((kw["temperature"], messages))
        return self.inner.complete(messages, **kw)

    def __getattr__(self, name):
        return getattr(self.inner, name)


QUESTIONS = [("Why did the car keep its speed at 7 seconds?", 7.2),
             ("Is the car behind us going to hit us??", 8.5),
             ("What is its predicted position now?", 9.5)]


@pytest.fixture(scope="module")
def own():
    """Our last stage (the default): X-CPS's evidence, integration/prompts."""
    recorder = Recorder()
    session = Session("red_light", llm=recorder, fast=True)
    return session, recorder, [session.ask(q, t) for q, t in QUESTIONS]


@pytest.fixture(scope="module")
def ride():
    """X-CPS's own templates plus one added system message."""
    recorder = Recorder()
    session = Session("red_light", llm=recorder, fast=True, own_prompt=False)
    replies = [session.ask("Why did the car keep its speed at 7 seconds?", 7.2),
               session.ask("Is the car behind us going to hit us??", 8.5),
               session.ask("What is its predicted position now?", 9.5)]
    return session, recorder, replies


def test_every_turn_is_answered_about_the_right_thing(ride):
    _, _, replies = ride
    assert [r["status"] for r in replies] == ["ok", "ok", "ok"]
    assert (replies[2]["about"]["agent"], replies[2]["about"]["seconds"]) == (2, 9.5)


def test_emotion_picks_the_style(ride):
    _, _, replies = ride
    assert replies[1]["emotion"]["state"] == "anxious"
    assert replies[1]["emotion"]["style"] == "anxious"
    assert "safety fact" in replies[1]["system_message"]


def test_only_the_explanation_call_gets_the_system_message(ride):
    _, recorder, replies = ride
    explanation = [m for t, m in recorder.sent if t != 0.0]
    reading = [m for t, m in recorder.sent if t == 0.0]
    assert explanation and all(m[0]["content"] == replies[-1]["system_message"]
                               for m in explanation[-1:])
    assert all(m[0].get("content") != replies[-1]["system_message"] for m in reading)


def test_the_scene_and_earlier_turns_reach_the_prompt(ride):
    _, _, replies = ride
    message = replies[2]["system_message"]
    assert "Agent 2" in message and "Earlier in this conversation" in message


def test_no_directive_and_no_context_adds_nothing():
    assert system_message(None, None) is None
    client = StyledClient(Recorder())
    client.complete([{"role": "user", "content": "q"}], model="m", temperature=0.7, max_tokens=5)
    assert client.inner.sent[-1][1] == [{"role": "user", "content": "q"}]


def test_own_prompt_places_road_users_in_the_car_frame(own):
    _, recorder, replies = own
    assert [r["status"] for r in replies] == ["ok", "ok", "ok"]
    explanation = [m for t, m in recorder.sent if t != 0.0]
    assert len(explanation) == 3  # one per question: X-CPS's own explanation call is not sent
    user = explanation[-1][1]["content"]
    assert "Agent 2:" in user and "behind" in user and "to the left" in user
    assert "relative_position" not in user and '"timestamp"' not in user
    assert "At most 2 short sentences" in explanation[1][0]["content"]  # anxious style


def test_clean_evidence_drops_coordinates_and_frame_timestamps():
    from integration.answer import clean_evidence

    raw = {"timestamp": 70.0, "agent_id": 2, "relative_position": [[28.8, -8.9], [28.4, -8.9]],
           "initial_position": {"x": 76.4, "y": -23.2}, "shap_value": 0.652197, "note": "kept"}
    assert clean_evidence(raw) == {"agent_id": 2, "shap_value": 0.652, "note": "kept"}


def test_reading_calls_can_go_to_another_model():
    class Counter:
        def __init__(self):
            self.n = 0

        def complete(self, messages, **_):
            self.n += 1
            return "x"

        def mark(self):
            return self.n

        def since(self, mark):
            return {"llm_calls": self.n - mark, "cost_usd": 0.0}

    answerer, reader = Counter(), Counter()
    client = StyledClient(answerer, reader=reader)
    mark = client.mark()
    client.complete([], model="", temperature=0.0, max_tokens=5)
    client.complete([], model="", temperature=0.7, max_tokens=5)
    assert (reader.n, answerer.n) == (1, 1) and client.since(mark)["llm_calls"] == 2
