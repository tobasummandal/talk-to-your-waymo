"""Fill in what a follow-up question leaves out, from the conversation's memory.

X-CPS reads each question on its own: "What was it doing then?" has no road user and no time,
so X-CPS answers about nobody at the moment the question was asked. `resolve` decides, for one
question, which road user and which moment it means, and records *why* (the `source` fields),
so every decision can be checked in the results.

Inputs: the question text, X-CPS's own reading of it (`KeyInfo`, from its key-information
prompt), its classification, the memory and the drive's clock. Rules, in order:

Road user
1. An id in the question ("agent 11") wins: `explicit`.
2. A described road user ("the vehicle on the right") is left to X-CPS's grounding, at the
   resolved moment: `described`.
3. "the other one / car / vehicle" is the most recently mentioned road user that is not the
   focus: `memory_other`.
4. A pronoun or "that car / the same vehicle" is the focus road user: `memory_pronoun`. A bare
   "it" counts only when the question type is about a road user (see `_AGENT_TYPES`); in "why
   did it slow down?" the "it" is the ego.
5. An elliptical turn ("And agent 8?", "What about the one behind?") keeps the previous turn's
   question type, with the road user it names.

Moment
1. "N seconds ago" is the clock minus N: `clock_relative` (checked first, because X-CPS reads
   "2 seconds ago" as the time "2 seconds").
2. A time in the question ("at 7 seconds"): `explicit`.
3. "now", "right now", "currently": the clock: `clock`.
4. "then", "at that time", "that decision", "anyway", any back-reference ("it", "that car",
   "the other one"), or an elliptical turn: the focus moment: `memory`.
5. Otherwise the clock: a new question is about the present.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from xtalk.memory.state import ConversationMemory

_WORD_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                 "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20,
                 "thirty": 30}

# Question types (X-CPS subcategories) whose subject is another road user, so "it" means it.
_AGENT_TYPES = {
    "AGENT_OBSERVED", "AGENT_PREDICTED", "AGENT_INFLUENCE", "AGENT_ACTION",
    "AGENT_NOT_OBSERVED", "ACTION_AT_TIME", "AGENT_AT_POSITION",
}

_ELLIPSIS = re.compile(r"^\s*(?:and|what about|how about|and what about|same (?:question )?for)\b", re.I)
_OTHER = re.compile(r"\bthe other (?:one|car|vehicle|agent|truck)\b", re.I)
_DEMONSTRATIVE = re.compile(
    r"\b(?:that|this|the same) (?:car|vehicle|agent|truck|one|road user)\b", re.I
)
# A road user named by number when X-CPS's reading missed it ("is A40 going to hit me?",
# "agent 114"): "A" + digits is case-sensitive so "a 5" never counts; a number followed by a unit
# ("car 8 seconds") is a time or a distance, not an id.
_SHORT_ID = re.compile(r"\bA(\d{1,4})\b")
_NAMED_ID = re.compile(r"\b(?:agent|vehicle|car|truck|pedestrian|cyclist)\s+#?(\d{1,4})\b"
                       r"(?!\s*(?:s|secs?|seconds?|m|metres?|meters?|mph)\b)", re.I)
_PRONOUN = re.compile(r"\b(?:it|its|it's|they|them|their)\b", re.I)
# "the car" with nothing after it is the passenger's own car (the ego), never a described road user
_OUR_CAR = re.compile(r"(?:the|our|my) (?:car|vehicle|self-driving car|ego(?: car)?)|ego|we|us", re.I)
_EGO = re.compile(r"\b(?:ego|we|us|our|you|your)\b", re.I)
_BACK = re.compile(
    r"\b(?:then|back then|at that (?:time|moment|point|second)|that (?:moment|decision|point)"
    r"|at the time|before that|anyway|that happened)\b",
    re.I,
)
# "How did agent 11 influence that?": a bare "that"/"this" closing the question points back.
_BARE_THAT = re.compile(r"\b(?:that|this)\s*[?.!]*\s*$", re.I)
_NOW = re.compile(r"\b(?:now|right now|currently|at the moment|at this (?:moment|point))\b", re.I)
_AGO = re.compile(r"\b(\d+(?:\.\d+)?|" + "|".join(_WORD_NUMBERS) + r") seconds? ago\b", re.I)


@dataclass
class Resolution:
    agent_id: int | None
    agent_source: str  # explicit | described | memory_pronoun | memory_other | none
    frame: int
    frame_source: str  # explicit | clock_relative | clock | memory
    elliptical: bool

    def as_dict(self) -> dict:
        return asdict(self)


def resolve(text: str, key_info, subcategory: str | None, memory: ConversationMemory,
            clock_frame: int, num_frames: int) -> Resolution:
    """The road user and moment `text` means. `key_info` is X-CPS's `KeyInfo` for `text`."""
    elliptical = bool(_ELLIPSIS.search(text)) and memory.focus.classification is not None
    if elliptical:
        subcategory = memory.focus.subcategory
    agent, agent_source = _agent(text, key_info, subcategory, memory, elliptical)
    frame, frame_source = _frame(text, key_info, memory, clock_frame, agent_source, elliptical)
    frame = min(max(frame, 0), num_frames - 1)
    return Resolution(agent, agent_source, frame, frame_source, elliptical)


def _agent(text, key_info, subcategory, memory, elliptical) -> tuple[int | None, str]:
    if key_info.agent_explicit_id is not None:
        return key_info.agent_explicit_id, "explicit"
    numbered = _numbered_id(text)
    if numbered is not None:
        return numbered, "explicit"
    if key_info.agent_is_fuzzy and _is_our_car(key_info.reference) and subcategory not in _AGENT_TYPES:
        return None, "ego"
    if key_info.agent_is_fuzzy and not _points_back(key_info.reference):
        return None, "described"
    focus = memory.focus.agent_id
    if _OTHER.search(text):
        other = memory.last_other_agent(exclude=focus)
        if other is not None:
            return other, "memory_other"
    if focus is not None:
        if _DEMONSTRATIVE.search(text):
            return focus, "memory_pronoun"
        about_agent = subcategory in _AGENT_TYPES
        # Only "what was it doing" can be about the ego or a road user; every other type in
        # _AGENT_TYPES needs a road user, so its "it" is one even when the ego is named too
        # ("If it was not observed, would the ego change its behaviour?").
        ego_subject = subcategory == "ACTION_AT_TIME" and _mentions_ego_as_subject(text)
        if _PRONOUN.search(text) and about_agent and not ego_subject:
            return focus, "memory_pronoun"
        if elliptical and about_agent:
            return focus, "memory_pronoun"
    return None, "none"


def _numbered_id(text: str) -> int | None:
    m = _SHORT_ID.search(text) or _NAMED_ID.search(text)
    return int(m.group(1)) if m else None


def _is_our_car(reference: str | None) -> bool:
    """gpt-4o reports "Why is the car slowing down?" as a fuzzy road user called "the car"."""
    return bool(_OUR_CAR.fullmatch((reference or "").strip(" .?!").strip()))


def _points_back(reference: str | None) -> bool:
    """True when X-CPS's fuzzy reference only points back ("its", "that car"), as newer models
    report it; a real description ("vehicle behind") is left to X-CPS's grounding."""
    ref = (reference or "").strip(" .?!").strip()
    return bool(ref) and bool(_PRONOUN.fullmatch(ref) or _DEMONSTRATIVE.fullmatch(ref)
                              or _OTHER.fullmatch(ref) or _OTHER.fullmatch("the " + ref))


def _mentions_ego_as_subject(text: str) -> bool:
    """True for "how did it affect the ego" style questions only when the ego is the subject."""
    return bool(re.search(r"\b(?:did|does|do|is|was|were|will|would)\s+(?:the\s+)?ego\b", text, re.I))


def _frame(text, key_info, memory, clock_frame, agent_source, elliptical) -> tuple[int, str]:
    # Before the explicit time: X-CPS reads "2 seconds ago" as the time "2 seconds".
    ago = _AGO.search(text)
    if ago:
        raw = ago.group(1).lower()
        seconds = float(_WORD_NUMBERS.get(raw, raw))
        return clock_frame - round(seconds / memory.dt_s), "clock_relative"
    if key_info.timestamp is not None:
        return key_info.timestamp, "explicit"
    if _NOW.search(text):
        return clock_frame, "clock"
    if memory.focus.frame is not None:
        from_memory = agent_source in ("memory_pronoun", "memory_other")
        # "How did agent 2 influence it?": the "it" points back, so the moment does too.
        anaphora = any(p.search(text) for p in (_PRONOUN, _DEMONSTRATIVE, _OTHER, _BARE_THAT))
        if _BACK.search(text) or elliptical or from_memory or anaphora:
            return memory.focus.frame, "memory"
    return clock_frame, "clock"
