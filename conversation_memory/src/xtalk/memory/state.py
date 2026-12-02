"""What the conversation remembers between turns.

`ConversationMemory` keeps every turn, the current *focus* (the road user, the moment and the
question type the conversation is about) and which road users were mentioned when. The resolver
(`resolve.py`) reads it to fill in what a follow-up leaves out; the runner writes each finished
turn back with `record`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_CITED = re.compile(r"\b[Aa]gent\s*(\d+)\b")


@dataclass
class Focus:
    """What the conversation is currently about. None means "not set yet"."""

    agent_id: int | None = None  # the last road user a turn was about
    frame: int | None = None  # the moment the last turn was about (not when it was asked)
    category: str | None = None
    subcategory: str | None = None
    classification: Any = None  # X-CPS Classification of the last answered turn, for ellipsis


@dataclass
class Turn:
    index: int
    text: str  # exactly what the passenger asked
    asked_frame: int  # the drive's clock when it was asked
    frame: int | None  # the moment the answer is about
    agent_id: int | None  # the road user the answer is about (X-CPS's grounding)
    category: str | None
    subcategory: str | None
    answer: str | None
    status: str
    cited_agents: list[int] = field(default_factory=list)
    resolution: dict = field(default_factory=dict)  # how memory filled the gaps (resolve.py)
    update: str | None = None  # what changed in the scene since the previous turn


@dataclass
class ConversationMemory:
    scene_id: str
    dt_s: float = 0.1
    turns: list[Turn] = field(default_factory=list)
    focus: Focus = field(default_factory=Focus)
    mentions: dict[int, list[int]] = field(default_factory=dict)  # agent id -> turn indices

    def record(self, turn: Turn, classification: Any = None) -> None:
        """Store a finished turn and move the focus to what it was about."""
        self.turns.append(turn)
        mentioned = set(turn.cited_agents)
        if turn.agent_id is not None:
            mentioned.add(turn.agent_id)
        for agent in mentioned:
            self.mentions.setdefault(agent, []).append(turn.index)
        if turn.status != "ok" and turn.frame is None:
            return  # a turn that went nowhere does not move the focus
        if turn.agent_id is not None:
            self.focus.agent_id = turn.agent_id
        if turn.frame is not None:
            self.focus.frame = turn.frame
        self.focus.category, self.focus.subcategory = turn.category, turn.subcategory
        if classification is not None:
            self.focus.classification = classification

    def last_other_agent(self, exclude: int | None) -> int | None:
        """The most recently mentioned road user other than `exclude` ("the other one")."""
        best, best_turn = None, -1
        for agent, turns in self.mentions.items():
            if agent != exclude and turns[-1] > best_turn:
                best, best_turn = agent, turns[-1]
        return best

    def seconds(self, frame: int | None) -> float | None:
        return None if frame is None else round(frame * self.dt_s, 2)

    @staticmethod
    def cited(answer: str | None) -> list[int]:
        """The road users an answer names ("Agent 2"), in order of first mention."""
        seen: list[int] = []
        for match in _CITED.findall(answer or ""):
            if int(match) not in seen:
                seen.append(int(match))
        return seen
