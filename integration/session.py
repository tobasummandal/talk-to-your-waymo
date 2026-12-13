"""One passenger's ride: speech or text in, an adapted, grounded answer out.

This is where the three parts meet (docs/INTEGRATION.md):

    question (typed, or Justin's SpeechTurn)
      -> EmotionEstimator (Kate's classifier, retrained, + HMM; Justin's voice channel)  -> style directive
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
    if model == "local" or model.startswith("local:"):
        # a free model on this computer (no key); "local:<hugging face id>" picks which
        from integration.local_llm import DEFAULT_LOCAL_MODEL, LocalLLM

        return LocalLLM(model.split(":", 1)[1] if ":" in model else DEFAULT_LOCAL_MODEL)
    from xtalk.llm import TalkLLM

    return TalkLLM(model)


def _is_local(model: str) -> bool:
    return model == "local" or model.startswith("local:")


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


# What the passenger hears at once, before anything is computed (INTEGRATION.md 6), by style.
ACKNOWLEDGEMENTS = {
    "anxious": "Checking that right now.",
    "confused": "Good question, let me look.",
    "curious": "Let me look at that.",
}
DEFAULT_ACKNOWLEDGEMENT = "One moment."
SLOW_NOTICE = "This one takes a bit longer, about 20 seconds."

# Said instead of nothing when X-CPS cannot answer (live UI only: benchmarks keep the failure).
_CAN_DO = "Ask me what the car did and why, or what another car was doing."
UNAVAILABLE = {
    # "what if agent 2 accelerated?": a new path has to be driven in CARLA, which we do not run
    "needs_carla": "I can't work out what another car would have done differently here. " + _CAN_DO,
    # X-CPS reads lights from camera images; nuPlan drives have none (and no recorded light here)
    "light": "I can't see the traffic light on this drive. " + _CAN_DO,
    "other": "Sorry, I couldn't work that one out. " + _CAN_DO,
}

# Question types X-CPS answers without attribution (facts and behaviour)
_NO_ATTRIBUTION = ("A", "B")


def _no_op(*_args):
    return None


class Session:
    def __init__(self, scene: str, model: str = "sol", *, emotion=True, fast=False, llm=None,
                 models=None, own_prompt=True, log=lambda _m: None, reading_model: str | None = None,
                 snap_s: float = 0.0, reader=None, explain_failures: bool = False):
        """`own_prompt`: answer with integration/prompts (X-CPS's evidence, our wording, positions
        in the car's frame); False keeps X-CPS's own templates plus one added system message.

        Live demo settings (benchmarks keep the defaults):
        `reading_model`: model for the two reading calls, e.g. "gpt-4o" (faster than Sol).
        `snap_s`: use precomputed scores up to this many seconds from the moment asked (0.3 for
        scenes precomputed every 0.5 s); never for what-ifs, whose edited scene is scored fresh.
        `reader`: a client for the two reading calls, given directly (the live server shares one).
        `explain_failures`: when X-CPS gives no answer (a what-if that needs CARLA, a light with no
        camera images, an error), say so in plain words (UNAVAILABLE) instead of returning none.
        """
        self.explain_failures = explain_failures
        self.models = models or _default_models(fast)
        self.scene = open_scene(scene, self.models, log=log)
        self.ctx = self.scene.ctx
        if reader is None:
            reader = _default_llm(reading_model) if reading_model and llm is None else None
        if reader is None and llm is None and _is_local(model):
            # a small local model does not keep X-CPS's strict reading formats; xtalk's rules do
            reader = _default_llm("offline")
        self.llm = StyledClient(llm or _default_llm(model), defer=own_prompt, reader=reader)
        self.snap_frames = round(snap_s / self.ctx.dt_s)
        self.memory = ConversationMemory(self.ctx.scene_id, self.ctx.dt_s)
        from integration import traffic_lights  # the drive's recorded lights, when extracted

        self.light_at = traffic_lights.light_words(scene) if isinstance(scene, str) else None
        self.estimator = None
        if emotion:
            from speech.estimator import EmotionEstimator

            self.estimator = EmotionEstimator()
        self._previous = None
        self.answered: list[dict] = []  # per turn: what our last stage needs to write it again

    # --- the two ways a question arrives -----------------------------------------------------

    # Both take two optional callbacks for a live UI or voice:
    #   on_status(event: dict): {"stage": "heard", "message": ...} at once, then
    #       {"stage": "understood", "agent", "seconds", "category", "slow", "message"} after reading;
    #   on_token(piece: str): the answer as it is written (our own last stage only).

    def ask(self, text: str, at_s: float, *, on_status=_no_op, on_token=None) -> dict:
        """A typed question asked at `at_s` seconds into the drive."""
        emotion = self.estimator.observe_text(text) if self.estimator else None
        return self._answer(text, at_s, emotion, on_status, on_token)

    def ask_spoken(self, turn, *, on_status=_no_op, on_token=None) -> dict:
        """A spoken question (speech.turn.SpeechTurn, times on the drive clock)."""
        emotion = self.estimator.observe_speech(turn) if self.estimator else None
        if emotion and emotion.get("needs_confirmation"):
            return {"text": turn.transcript, "asked_at_s": turn.t_onset, "status": "confirm",
                    "answer": f"Did you ask: \"{turn.transcript}\"?", "emotion": emotion}
        return self._answer(turn.transcript, turn.t_onset, emotion, on_status, on_token)

    def ask_with_emotion(self, text: str, at_s: float, emotion: dict | None, *, on_status=_no_op,
                         on_token=None) -> dict:
        """A question whose emotion was already estimated elsewhere (mock D's emotion server keeps the
        ride's estimate in the page): `emotion` has at least `style` and `directive`."""
        return self._answer(text, at_s, emotion, on_status, on_token)

    def _light(self, frame: int) -> str | None:
        return self.light_at(frame) if self.light_at else None

    def restyle(self, turn: int, emotion: dict, *, on_token=None) -> dict:
        """Turn `turn`'s answer written again for another style (the passenger corrected the
        estimate): the same X-CPS evidence and moment, only our last stage runs again."""
        if not 0 <= turn < len(self.answered) or self.answered[turn] is None:
            raise ValueError(f"turn {turn} has no answer written by our last stage to re-style")
        a, mark, start = self.answered[turn], self.llm.mark(), time.perf_counter()
        messages = build_messages(a["text"], a["asked_s"], a["about_s"], a["agent"], a["evidence"],
                                  self.ctx, a["frame"], emotion.get("directive"), a["context"],
                                  self._light(a["frame"]))
        answer = self._write(messages, on_token)
        return {"turn": turn, "answer": answer, "messages": messages,
                "emotion": {k: emotion.get(k) for k in ("state", "confidence", "style", "directive", "reason")},
                "latency_s": round(time.perf_counter() - start, 2), **self.llm.since(mark)}

    def _write(self, messages, on_token=None) -> str:
        """Our last stage's one call: streamed when the client can, else in one piece."""
        answer, sent = None, []
        if on_token is not None and hasattr(self.llm.inner, "stream"):
            def forward(piece):
                sent.append(piece)
                on_token(piece)
            try:
                answer = self.llm.inner.stream(messages, forward, temperature=0.7, max_tokens=1500)
            except Exception:  # noqa: BLE001 - e.g. a reasoning model streamed nothing
                if sent:  # the passenger already heard part of it: don't start over
                    raise
                answer = None
        if answer is None:
            answer = self.llm.inner.complete(messages, model="", temperature=0.7, max_tokens=1500)
            if on_token is not None:
                on_token(answer)
        return answer

    # --- live-demo helpers ------------------------------------------------------------------------

    def _set_snap(self, category: str | None) -> None:
        if hasattr(self.models, "snap_frames"):
            self.models.snap_frames = 0 if category == "E" else self.snap_frames
            self.models.last_snap = None
        if hasattr(self.models, "last_scored_s"):
            self.models.last_scored_s, self.models.last_from_cache = None, False

    def _needs_scoring(self, category: str | None, frame: int) -> bool:
        """Whether this question will wait for attribution (about 24 s on a laptop)."""
        if category in _NO_ATTRIBUTION:
            return False
        if category == "E" or not hasattr(self.models, "cached_frame"):
            return category == "E"
        return self.models.cached_frame(self.ctx, frame) is None

    # --- one turn -------------------------------------------------------------------------------

    def _answer(self, text: str, at_s: float, emotion: dict | None, on_status=_no_op,
                on_token=None) -> dict:
        ctx, memory = self.ctx, self.memory
        start, mark = time.perf_counter(), self.llm.mark()
        stages = []  # (stage, seconds): where this answer's wait went, measured

        def lap(name, since=[start]):  # noqa: B006 - the running clock of this turn
            now = time.perf_counter()
            stages.append([name, round(now - since[0], 3)])
            since[0] = now

        style = (emotion or {}).get("style")
        on_status({"stage": "heard", "message": ACKNOWLEDGEMENTS.get(style, DEFAULT_ACKNOWLEDGEMENT)})
        clock_frame = ctx.frame(at_s)
        asked, resolution = _read_memory(text, at_s, clock_frame, ctx, memory, self.llm)
        lap("read the question (type, key information) + memory")
        category = asked.question.category
        self._set_snap(category)
        slow = self._needs_scoring(category, resolution.frame)
        on_status({"stage": "understood", "agent": resolution.agent_id,
                   "seconds": round(resolution.frame * ctx.dt_s, 2), "category": category,
                   "slow": slow, "message": SLOW_NOTICE if slow else None})
        keep = set(memory.mentions) | ({resolution.agent_id} - {None})
        now = snap.take(ctx, clock_frame, keep)
        at_question = snap.take(ctx, resolution.frame, keep)
        update = snap.update_message(self._previous, now) if self._previous else None
        context = prompt_context(memory, text, clock_frame, resolution.as_dict(), now,
                                 at_question, update, self.scene.timeline)

        directive = (emotion or {}).get("directive")
        self.llm.set_turn(directive, context)
        result = explain_question("xcps", ctx, asked.question, self.llm, models=self.models,
                                  asked=asked)
        lap("X-CPS evidence" + (" (attribution scored now)" if slow else ""))
        agent, frame, category, subcategory = _grounded(result)
        status = result.meta.get("status", "error")
        answer = result.answer
        evidence = evidence_of(result)
        messages, answered = None, None
        at = frame if frame is not None else resolution.frame
        light_question = "TRAFFIC_LIGHT" in (subcategory or "")
        # not for what-ifs: "what if the light had been red" needs the detector, not the log
        light_only = (answer is None and status == "error" and light_question and category != "E"
                      and self._light(at) is not None)
        if light_only:
            # X-CPS reads lights from camera images, which nuPlan drives do not have; the drive's
            # recorded light answers instead (traffic_lights.py), through our last stage
            evidence = {"traffic_light": {"state": self._light(at), "source": "the drive's log (nuPlan's recorded "
                        "light state for the car's lane); X-CPS's camera-based light detector has no images "
                        "on this drive"}}
            status, frame = "ok", at
        # X-CPS could not tell which road user the question means ("that car" with nothing earlier to
        # point to): its note lists every road user and is not for the passenger, so our last stage
        # asks which one they mean, from the road users the prompt already lists (live demo only)
        unresolved = status == "unresolved_reference" and self.explain_failures
        if unresolved:
            note = result.meta.get("note") or ""
            evidence = {"unresolved_reference": note.split(" Road users seen")[0].split(" No road user is seen")[0]
                        + " Ask which road user they mean."}
        if self.llm.deferred is not None or light_only or unresolved:  # our last stage: X-CPS's evidence, our prompt
            about_s = round(at * ctx.dt_s, 2)
            messages = build_messages(text, at_s, about_s, agent, evidence,
                                      ctx, at, directive, context, self._light(at))
            answer = self._write(messages, on_token)
            self.llm.last_system_message = messages[0]["content"]
            answered = {"text": text, "asked_s": at_s, "about_s": about_s, "agent": agent,
                        "evidence": evidence, "frame": at, "context": context}
            writer = getattr(self.llm.inner, "model_id", None) or getattr(self.llm.inner, "model_key", "")
            lap(f"answer written ({writer})" if writer else "answer written")
        elif on_token is not None and answer:
            on_token(answer)
        if not answer and self.explain_failures:
            reason = ("needs_carla" if status == "needs_carla"
                      else "light" if light_question and status == "error" else "other")
            answer = UNAVAILABLE[reason]
            if on_token is not None:
                on_token(answer)
        turn = Turn(len(memory.turns), text, clock_frame, frame, agent, category, subcategory,
                    answer, status, ConversationMemory.cited(answer),
                    resolution.as_dict(), update)
        memory.record(turn, asked.classification)
        self._previous = now
        self.answered.append(answered)
        return {
            "text": text, "asked_at_s": at_s, "status": status, "answer": answer,
            "evidence": evidence,
            "about": {"agent": agent, "seconds": None if frame is None else round(frame * ctx.dt_s, 2),
                      "category": category, "subcategory": subcategory},
            "xcps_note": result.meta.get("note") or result.meta.get("error"),
            "resolution": resolution.as_dict(), "update": update,
            "snapped_from_s": None if not getattr(self.models, "last_snap", None)
            else round(self.models.last_snap[1] * ctx.dt_s, 2),
            # X-CPS's scoring of this moment: how long it takes from scratch, and whether this answer
            # waited for it or reused precomputed scores (None: no scoring, or time not recorded)
            "scoring": None if getattr(self.models, "last_scored_s", None) is None else {
                "seconds": self.models.last_scored_s, "precomputed": self.models.last_from_cache},
            "emotion": None if emotion is None else {
                k: emotion.get(k) for k in ("state", "confidence", "style", "directive", "reason")},
            "system_message": self.llm.last_system_message,
            "messages": messages, "context": context, "turn": len(memory.turns) - 1,
            "stages": stages,
            "latency_s": round(time.perf_counter() - start, 2),
            **self.llm.since(mark),
        }
