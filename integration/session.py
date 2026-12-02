"""One passenger's ride: speech or text in, an adapted, grounded answer out.

This is where the three parts meet (docs/INTEGRATION.md):

    question (typed, or Justin's SpeechTurn)
      -> EmotionEstimator (Kate's classifier + HMM; Justin's voice channel)  -> style directive
      -> conversation memory (xtalk): which road user and moment, what changed -> prompt context
      -> X-CPS, unmodified, through StyledClient (directive + context added)  -> answer

A spoken question is placed on the drive clock at `SpeechTurn.t_onset`, when the passenger started
talking, not when they finished (INTEGRATION.md 2a: at 10 m/s a 4 s question spans 40 m).

    session = Session("red_light", model="sol")
    reply = session.ask("Why did the car keep its speed?", at_s=7.2)
    reply["answer"], reply["emotion"]["style"], reply["resolution"]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "emotion_classifier", ROOT / "conversation_memory" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from xcps.explain.pipeline import explain_question  # noqa: E402

from integration.answer import build_messages, evidence_of  # noqa: E402
from integration.styled_llm import StyledClient  # noqa: E402
from xtalk.memory import ConversationMemory, Turn  # noqa: E402
from xtalk.memory import snapshot as snap  # noqa: E402
from xtalk.memory.context import prompt_context  # noqa: E402
from xtalk.runner import _grounded, _read_memory, open_scene  # noqa: E402


def _default_llm(model: str):
    if model == "offline":
        from xtalk.offline import OfflineLLM

        return OfflineLLM()
    from xtalk.llm import TalkLLM

    return TalkLLM(model)


def _default_models(fast: bool):
    from xtalk.evidence_cache import CachedModels

    cfg = None
    if fast:
        from xcps.explain.attribution.planner_shap import AttributionConfig

        cfg = AttributionConfig(seed=0, nsamples=64, background_size=16, variance_top=100,
                                sensitivity_top=30, top_k=10)
    models = CachedModels.load(cfg)
    if fast:  # as `xtalk run --fast`: cheap scores stay out of the real cache
        from xtalk import config

        models.cache_dir = config.CACHE / "attribution-fast"
    return models


class Session:
    def __init__(self, scene: str, model: str = "sol", *, emotion=True, fast=False, llm=None,
                 models=None, own_prompt=True, log=lambda _m: None):
        """`own_prompt`: answer with integration/prompts (X-CPS's evidence, our wording, positions
        in the car's frame); False keeps X-CPS's own templates plus one added system message."""
        self.models = models or _default_models(fast)
        self.scene = open_scene(scene, self.models, log=log)
        self.ctx = self.scene.ctx
        self.llm = StyledClient(llm or _default_llm(model), defer=own_prompt)
        self.memory = ConversationMemory(self.ctx.scene_id, self.ctx.dt_s)
        self.estimator = None
        if emotion:
            from speech.estimator import EmotionEstimator

            self.estimator = EmotionEstimator()
        self._previous = None

    # --- the two ways a question arrives -----------------------------------------------------

    def ask(self, text: str, at_s: float) -> dict:
        """A typed question asked at `at_s` seconds into the drive."""
        emotion = self.estimator.observe_text(text) if self.estimator else None
        return self._answer(text, at_s, emotion)

    def ask_spoken(self, turn) -> dict:
        """A spoken question (speech.turn.SpeechTurn, times on the drive clock)."""
        emotion = self.estimator.observe_speech(turn) if self.estimator else None
        if emotion and emotion.get("needs_confirmation"):
            return {"text": turn.transcript, "asked_at_s": turn.t_onset, "status": "confirm",
                    "answer": f"Did you ask: \"{turn.transcript}\"?", "emotion": emotion}
        return self._answer(turn.transcript, turn.t_onset, emotion)

    # --- one turn -------------------------------------------------------------------------------

    def _answer(self, text: str, at_s: float, emotion: dict | None) -> dict:
        ctx, memory = self.ctx, self.memory
        start, mark = time.perf_counter(), self.llm.mark()
        clock_frame = ctx.frame(at_s)
        asked, resolution = _read_memory(text, at_s, clock_frame, ctx, memory, self.llm)
        keep = set(memory.mentions) | ({resolution.agent_id} - {None})
        now = snap.take(ctx, clock_frame, keep)
        at_question = snap.take(ctx, resolution.frame, keep)
        update = snap.update_message(self._previous, now) if self._previous else None
        context = prompt_context(memory, text, clock_frame, resolution.as_dict(), now,
                                 at_question, update, self.scene.timeline)

        self.llm.set_turn(emotion["directive"] if emotion else None, context)
        result = explain_question("xcps", ctx, asked.question, self.llm, models=self.models,
                                  asked=asked)
        agent, frame, category, subcategory = _grounded(result)
        status = result.meta.get("status", "error")
        answer = result.answer
        if self.llm.deferred is not None:  # our last stage: X-CPS's evidence, our prompt
            at = frame if frame is not None else resolution.frame
            messages = build_messages(text, at_s, round(at * ctx.dt_s, 2), agent, evidence_of(result),
                                      ctx, at, emotion["directive"] if emotion else None, context)
            answer = self.llm.inner.complete(messages, model="", temperature=0.7, max_tokens=1500)
            self.llm.last_system_message = messages[0]["content"]
        turn = Turn(len(memory.turns), text, clock_frame, frame, agent, category, subcategory,
                    answer, status, ConversationMemory.cited(answer),
                    resolution.as_dict(), update)
        memory.record(turn, asked.classification)
        self._previous = now
        return {
            "text": text, "asked_at_s": at_s, "status": status, "answer": answer,
            "evidence": evidence_of(result),
            "about": {"agent": agent, "seconds": None if frame is None else round(frame * ctx.dt_s, 2),
                      "category": category, "subcategory": subcategory},
            "resolution": resolution.as_dict(), "update": update,
            "emotion": None if emotion is None else {
                k: emotion[k] for k in ("state", "confidence", "style", "directive", "reason")},
            "system_message": self.llm.last_system_message,
            "latency_s": round(time.perf_counter() - start, 2),
            **self.llm.since(mark),
        }
