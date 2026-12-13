"""The language-model client every experiment goes through.

`TalkLLM` has X-CPS's client interface, `complete(messages, *, model, temperature, max_tokens)`,
so X-CPS's own pipeline can call it unchanged. It differs from X-CPS's `OpenAIClient` in five ways:

1. **Model override.** X-CPS's configs say `gpt-4o`; the `model` argument is ignored and the
   model this client was built for is called instead, so one X-CPS install serves both models.
2. **Parameter differences.** Newer models may refuse `max_tokens` (they want
   `max_completion_tokens`) or a `temperature` other than the default. A refusal is detected
   once per model, remembered, and the call is sent again in the accepted form.
3. **Response cache.** A call with the same model, settings and messages is answered from
   `cache/llm/` at no cost, so re-running an experiment or a report is free and repeatable.
   `salt` separates repeats that must not share answers.
4. **Spend ledger.** Every call that reaches the API appends its token counts and cost to
   `runs/ledger.jsonl`.
5. **Budget stop.** No call is sent once the ledger's total reaches `budget_usd`.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from xtalk import config

# X-CPS's information-retrieval prompts print the frame number where seconds belong: "**Timestamp**:
# 70s" (prompts/info_retrieval_timestamp.txt) and "- **Timestamp**: 70" (traffic-light data) for
# 7.0 s; its reference results show the same. gpt-4o tends to ignore it; newer models repeat it
# ("the data is for 70 seconds"). Corrected here for every variant alike. Whole numbers only:
# "7.0" is already seconds.
_FRAME_AS_SECONDS = re.compile(r"(\*\*Timestamp\*\*: )(\d+)s?(?![\d.])")
FRAME_S = 0.1


def fix_frame_timestamps(messages: list[dict]) -> list[dict]:
    """`messages` with X-CPS's frame-as-seconds timestamp line converted to seconds."""
    def fix(text):
        return _FRAME_AS_SECONDS.sub(lambda m: f"{m.group(1)}{int(m.group(2)) * FRAME_S:g}s", text)
    return [{**m, "content": fix(m["content"])} if isinstance(m.get("content"), str) else m
            for m in messages]


class BudgetExceeded(RuntimeError):
    """The ledger's total spend reached the budget; nothing more is sent."""


class EmptyReply(RuntimeError):
    """The model returned no text even after more output tokens were allowed."""


@dataclass
class CallRecord:
    model: str
    api_id: str
    kind: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    cache_hit: bool = False


def ledger_total(path: Path = config.LEDGER) -> float:
    """Dollars spent so far by every run that wrote to the ledger."""
    if not path.is_file():
        return 0.0
    total = 0.0
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                total += json.loads(line).get("cost_usd", 0.0)
    return total


def _usage(response) -> tuple[int, int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0, 0
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
    return prompt, cached, completion, reasoning


@dataclass
class TalkLLM:
    """One model behind X-CPS's client interface. `sdk` replaces the OpenAI client in tests."""

    model_key: str
    sdk: object | None = None
    cache_dir: Path | None = field(default_factory=lambda: config.CACHE / "llm")
    ledger: Path = config.LEDGER
    budget: float | None = None
    salt: str = ""
    calls: list[CallRecord] = field(default_factory=list)

    def __post_init__(self):
        self.spec = config.model_spec(self.model_key)
        self.budget = config.budget_usd() if self.budget is None else self.budget
        if self.sdk is None:
            from openai import OpenAI

            key = config.api_key()
            if key is None:
                raise RuntimeError(
                    "OPENAI_API_KEY is not set: put it in conversation_memory/.env (see .env.example), or "
                    "run with --offline"
                )
            self.sdk = OpenAI(api_key=key, max_retries=5)
        # What this model accepts, learned from its refusals and kept for the run.
        self._tokens_param = "max_tokens"
        self._send_temperature = True

    # --- the interface X-CPS calls ---------------------------------------------------------

    def complete(self, messages: list[dict], *, model: str, temperature: float, max_tokens: int) -> str:
        del model  # X-CPS's configured model; this client's own model is used instead
        messages = fix_frame_timestamps(messages)
        kind = "query" if temperature == 0.0 else "explanation"
        key = self._cache_key(messages, temperature, max_tokens)
        cached = self._cache_get(key)
        if cached is not None:
            self.calls.append(CallRecord(self.model_key, self.spec.api_id, kind, cache_hit=True))
            return cached
        spent = ledger_total(self.ledger)
        if spent >= self.budget:
            raise BudgetExceeded(f"spent ${spent:.2f} of the ${self.budget:.2f} budget; stopping")
        text, record = self._send(messages, temperature, max_tokens, kind)
        self.calls.append(record)
        self._ledger_append(record)
        self._cache_put(key, text)
        return text

    def stream(self, messages: list[dict], on_token, *, temperature: float = 0.7,
               max_tokens: int = 1500) -> str:
        """As `complete` for an explanation call, but hands the text to `on_token(piece)` as it
        arrives, so a UI or voice can start before the answer is finished. A cached answer is
        handed over in one piece. Same cache, ledger and budget as `complete`."""
        messages = fix_frame_timestamps(messages)
        key = self._cache_key(messages, temperature, max_tokens)
        cached = self._cache_get(key)
        if cached is not None:
            self.calls.append(CallRecord(self.model_key, self.spec.api_id, "explanation", cache_hit=True))
            on_token(cached)
            return cached
        spent = ledger_total(self.ledger)
        if spent >= self.budget:
            raise BudgetExceeded(f"spent ${spent:.2f} of the ${self.budget:.2f} budget; stopping")
        from openai import BadRequestError

        for _ in range(6):
            kwargs = {"model": self.spec.api_id, "messages": messages, self._tokens_param: max_tokens,
                      "stream": True, "stream_options": {"include_usage": True}}
            if self._send_temperature:
                kwargs["temperature"] = temperature
            start, pieces, usage = time.perf_counter(), [], None
            try:
                for chunk in self.sdk.chat.completions.create(**kwargs):
                    if getattr(chunk, "usage", None) is not None:
                        usage = chunk
                    for choice in chunk.choices or []:
                        piece = getattr(choice.delta, "content", None)
                        if piece:
                            pieces.append(piece)
                            on_token(piece)
            except BadRequestError as err:
                if pieces or not self._adapt(str(err)):
                    raise
                continue
            text = "".join(pieces)
            prompt, cached_tokens, completion, reasoning = _usage(usage) if usage else (0, 0, 0, 0)
            record = CallRecord(self.model_key, self.spec.api_id, "explanation", prompt, cached_tokens,
                                completion, reasoning, self.spec.cost(prompt, cached_tokens, completion),
                                time.perf_counter() - start)
            self.calls.append(record)
            self._ledger_append(record)
            if not text:
                raise EmptyReply(f"{self.spec.api_id} streamed no text")
            self._cache_put(key, text)
            return text
        raise RuntimeError(f"{self.spec.api_id}: gave up after repeated parameter refusals")

    # --- sending, with the parameter fallbacks -------------------------------------------------

    def _send(self, messages, temperature, max_tokens, kind) -> tuple[str, CallRecord]:
        from openai import BadRequestError

        limit = max_tokens
        for _ in range(6):
            kwargs = {"model": self.spec.api_id, "messages": messages, self._tokens_param: limit}
            if self._send_temperature:
                kwargs["temperature"] = temperature
            start = time.perf_counter()
            try:
                response = self.sdk.chat.completions.create(**kwargs)
            except BadRequestError as err:
                if not self._adapt(str(err)):
                    raise
                continue
            latency = time.perf_counter() - start
            choice = response.choices[0]
            text = choice.message.content
            prompt, cached, completion, reasoning = _usage(response)
            record = CallRecord(
                self.model_key, self.spec.api_id, kind, prompt, cached, completion, reasoning,
                self.spec.cost(prompt, cached, completion), latency,
            )
            if text:
                return text, record
            # A reasoning model can spend the whole allowance thinking and return nothing.
            self._ledger_append(record)
            if getattr(choice, "finish_reason", None) == "length" and limit < 4 * max_tokens:
                limit *= 2
                continue
            raise EmptyReply(f"{self.spec.api_id} returned no text (finish: {choice.finish_reason})")
        raise RuntimeError(f"{self.spec.api_id}: gave up after repeated parameter refusals")

    def _adapt(self, error: str) -> bool:
        """Change the request after a refusal; False when the refusal is not about parameters."""
        # Two calls can be in flight at once (the memory's reading calls): both get the same refusal,
        # and the second must retry with the setting the first one already switched, not give up.
        text = error.lower()
        if "max_tokens" in text:
            self._tokens_param = "max_completion_tokens"
            return True
        if "temperature" in text:
            self._send_temperature = False
            return True
        return False

    # --- cache and ledger -------------------------------------------------------------------------

    def _cache_key(self, messages, temperature, max_tokens) -> str:
        payload = json.dumps(
            [self.spec.api_id, temperature, max_tokens, self.salt, messages], sort_keys=True
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> str | None:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / key[:2] / f"{key}.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["text"]

    def _cache_put(self, key: str, text: str) -> None:
        if self.cache_dir is None:
            return
        path = self.cache_dir / key[:2] / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": self.spec.api_id, "text": text}), encoding="utf-8")

    def _ledger_append(self, record: CallRecord) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": time.time(), **record.__dict__}
        with open(self.ledger, "a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")

    # --- totals for one turn -------------------------------------------------------------------

    def mark(self) -> int:
        return len(self.calls)

    def since(self, mark: int) -> dict:
        """Token, cost and latency totals of the calls made after `mark()`."""
        calls = self.calls[mark:]
        return {
            "llm_calls": len(calls),
            "cache_hits": sum(c.cache_hit for c in calls),
            "prompt_tokens": sum(c.prompt_tokens for c in calls),
            "completion_tokens": sum(c.completion_tokens for c in calls),
            "reasoning_tokens": sum(c.reasoning_tokens for c in calls),
            "cost_usd": round(sum(c.cost_usd for c in calls), 6),
            "llm_latency_s": round(sum(c.latency_s for c in calls), 3),
        }
