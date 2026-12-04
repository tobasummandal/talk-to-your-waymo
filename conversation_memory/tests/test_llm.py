"""TalkLLM: model override, parameter fallbacks, cache, ledger and the budget stop."""

from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError

from xtalk.llm import BudgetExceeded, TalkLLM, ledger_total

MESSAGES = [{"role": "user", "content": "hi"}]


def response(text="answer", prompt=1000, completion=100, cached=0, reasoning=0, finish="stop"):
    usage = SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
    )
    choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)
    return SimpleNamespace(choices=[choice], usage=usage)


def bad_request(message):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return BadRequestError(message, response=httpx.Response(400, request=request), body=None)


class FakeSDK:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def client(tmp_path, replies, budget=100.0, model="sol"):
    sdk = FakeSDK(replies)
    llm = TalkLLM(model, sdk=sdk, cache_dir=tmp_path / "cache", ledger=tmp_path / "ledger.jsonl",
                  budget=budget)
    return llm, sdk


def call(llm, temperature=0.7):
    return llm.complete(MESSAGES, model="gpt-4o", temperature=temperature, max_tokens=2000)


def test_the_configured_model_replaces_xcps_model(tmp_path):
    llm, sdk = client(tmp_path, [response()])
    assert call(llm) == "answer"
    assert sdk.calls[0]["model"] == llm.spec.api_id != "gpt-4o"


def test_refused_parameters_are_switched_and_remembered(tmp_path):
    llm, sdk = client(tmp_path, [
        bad_request("Unsupported parameter: 'max_tokens'; use 'max_completion_tokens'"),
        bad_request("Unsupported value: 'temperature' does not support 0.7"),
        response("first"), response("second"),
    ])
    assert call(llm) == "first"
    last = sdk.calls[-1]
    assert "max_completion_tokens" in last and "max_tokens" not in last and "temperature" not in last
    llm.complete([{"role": "user", "content": "other"}], model="x", temperature=0.7, max_tokens=5)
    assert len(sdk.calls) == 4  # no new refusals: the accepted form was remembered


def test_a_refusal_already_handled_by_a_parallel_call_is_retried(tmp_path):
    # The memory sends its two reading calls together: both go out with max_tokens, the first
    # refusal switches the setting, and the second refusal arrives after the switch.
    llm, sdk = client(tmp_path, [bad_request("Unsupported parameter: 'max_tokens'"), response("ok")])
    llm._tokens_param = "max_completion_tokens"  # switched by the other call in the meantime
    llm._send_temperature = False
    assert call(llm) == "ok"
    assert "max_completion_tokens" in sdk.calls[-1]


def test_a_reasoning_model_that_ran_out_of_tokens_gets_more(tmp_path):
    llm, sdk = client(tmp_path, [response(text="", finish="length"), response("done")])
    llm._tokens_param = "max_completion_tokens"
    assert call(llm) == "done"
    assert sdk.calls[1]["max_completion_tokens"] == 4000


def test_cache_makes_a_repeat_free_and_salt_separates_repeats(tmp_path):
    llm, sdk = client(tmp_path, [response("one"), response("two")])
    assert call(llm) == call(llm) == "one"
    assert len(sdk.calls) == 1 and llm.calls[-1].cache_hit
    llm.salt = "repeat-1"
    assert call(llm) == "two"


def test_cost_goes_to_the_ledger_and_the_budget_stops_calls(tmp_path):
    llm, _ = client(tmp_path, [response(prompt=1_000_000, completion=0)], budget=1.0)
    call(llm)
    assert ledger_total(tmp_path / "ledger.jsonl") == pytest.approx(llm.spec.price_in)
    with pytest.raises(BudgetExceeded):
        llm.complete([{"role": "user", "content": "new"}], model="x", temperature=0.0, max_tokens=5)


def test_turn_totals(tmp_path):
    llm, _ = client(tmp_path, [response(prompt=2000, completion=300, reasoning=100)])
    mark = llm.mark()
    call(llm)
    totals = llm.since(mark)
    assert totals["prompt_tokens"] == 2000 and totals["reasoning_tokens"] == 100
    assert totals["cost_usd"] == pytest.approx(llm.spec.cost(2000, 0, 300))


def test_x_cps_frame_timestamp_is_sent_as_seconds():
    from xtalk.llm import fix_frame_timestamps

    sent = fix_frame_timestamps([{"role": "user", "content": "data\n**Timestamp**: 84s\nother 84s"}])
    assert sent[0]["content"] == "data\n**Timestamp**: 8.4s\nother 84s"
    light = fix_frame_timestamps([{"role": "user", "content": "- **Timestamp**: 70\n**Timestamp**: 7.0"}])
    assert light[0]["content"] == "- **Timestamp**: 7s\n**Timestamp**: 7.0"


def chunk(text=None, usage=None):
    delta = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[] if text is None else [SimpleNamespace(delta=delta)], usage=usage)


def test_stream_hands_over_pieces_and_caches_the_whole(tmp_path):
    usage = response(prompt=500, completion=20).usage
    llm, sdk = client(tmp_path, [[chunk("The car "), chunk("slowed."), chunk(usage=usage)]])
    pieces = []
    assert llm.stream(MESSAGES, pieces.append) == "The car slowed."
    assert pieces == ["The car ", "slowed."] and sdk.calls[0]["stream"] is True
    assert llm.calls[-1].prompt_tokens == 500 and ledger_total(tmp_path / "ledger.jsonl") > 0
    again = []
    assert llm.stream(MESSAGES, again.append) == "The car slowed." and again == ["The car slowed."]
    assert len(sdk.calls) == 1  # second time from the cache
