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


@pytest.fixture(scope="module")
def ride():
    recorder = Recorder()
    session = Session("red_light", llm=recorder, fast=True)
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
