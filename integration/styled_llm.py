"""StyledClient: X-CPS's LLM client with the passenger's state and the conversation added.

docs/INTEGRATION.md sections 1-2: every X-CPS language-model call goes through one injected client
(`LLMClient.complete`), so the answer can be adapted without editing X-CPS. X-CPS makes two kinds of
call per question: two reading calls at temperature 0 (category and key information), which are left
alone, and one explanation call, which gets one extra system message in front:

- the emotion estimator's style directive (emotion_classifier/speech/style.py), and
- what the conversation memory knows (conversation_memory/src/xtalk/memory/context.py).

The wording of that message is `system_message` below: the prompt the team is designing. X-CPS's own
C/D/E templates still ask for a 3-paragraph answer, so a short "anxious" style competes with them;
see integration/README.md, "What still has to change".
"""

from __future__ import annotations


def system_message(directive: str | None, context: dict | None) -> str | None:
    """The extra system message for one explanation call, or None for none.

    A first version: the style directive, then the memory's scene update and the last turns.
    """
    parts = []
    if directive:
        parts.append(f"Answer style for this passenger: {directive} "
                     "The style may change tone and length, never the facts in the data below.")
    if context:
        if context.get("scene_at_question"):
            # gaps and speeds from the recorded scene: the safety fact an anxious answer leads with,
            # which X-CPS's own evidence for a single question often leaves out
            parts.append("Recorded scene at the moment the question is about (positions relative "
                         f"to the passenger's car): {context['scene_at_question']}")
        if context.get("update"):
            parts.append(f"The car has kept driving since the last question. {context['update']} "
                         "Mention this first if it matters to the answer.")
        recent = context.get("recent_turns") or []
        if recent:
            lines = [f"- at {t['asked_at_s']} s the passenger asked {t['question']!r}; answered about "
                     f"{'Agent ' + str(t['agent_id']) if t['agent_id'] is not None else 'the ego car'}"
                     f" at {t['seconds']} s" for t in recent]
            parts.append("Earlier in this conversation:\n" + "\n".join(lines)
                         + "\nDo not repeat an earlier answer; say what is new.")
    return "\n\n".join(parts) or None


class StyledClient:
    """An `LLMClient` (X-CPS's protocol) wrapping another one, normally `xtalk.llm.TalkLLM`."""

    DEFERRED = "(answer written by integration.answer)"

    def __init__(self, inner, defer: bool = False, reader=None):
        """`defer`: hold X-CPS's explanation call back (keep its messages in `deferred`) so that
        integration.answer writes the answer from X-CPS's evidence with our own prompt.
        `reader`: another client for the reading calls (temperature 0), e.g. a faster model."""
        self.inner = inner
        self.reader = reader
        self.defer = defer
        self.deferred: list | None = None
        self.directive: str | None = None
        self.context: dict | None = None
        self.last_system_message: str | None = None

    def set_turn(self, directive: str | None, context: dict | None) -> None:
        """What the next explanation call should know: set once per question."""
        self.directive, self.context, self.deferred = directive, context, None

    def complete(self, messages, *, model, temperature, max_tokens):
        if temperature == 0.0 and self.reader is not None:
            return self.reader.complete(messages, model=model, temperature=temperature,
                                        max_tokens=max_tokens)
        if temperature != 0.0 and self.defer:  # integration.answer will write this one
            self.deferred = messages
            return self.DEFERRED
        if temperature != 0.0:  # the explanation call; the reading calls run at temperature 0
            extra = system_message(self.directive, self.context)
            self.last_system_message = extra
            if extra:
                messages = [{"role": "system", "content": extra}, *messages]
        return self.inner.complete(messages, model=model, temperature=temperature,
                                   max_tokens=max_tokens)

    def mark(self):
        return self.inner.mark(), (self.reader.mark() if self.reader is not None else 0)

    def since(self, mark) -> dict:
        """Totals of both clients' calls after `mark()` (llm_latency_s adds up calls sent together)."""
        totals = self.inner.since(mark[0])
        if self.reader is not None:
            for key, value in self.reader.since(mark[1]).items():
                totals[key] = round(totals[key] + value, 6)
        return totals

    def __getattr__(self, name):  # mark/since/calls and the rest of TalkLLM's helpers
        return getattr(self.inner, name)
