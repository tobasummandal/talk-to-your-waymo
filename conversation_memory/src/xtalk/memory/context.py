"""The memory's hand-off to the prompt: everything about the conversation, as one dict.

This module does not write a prompt; the prompt is built elsewhere and decides what to use.
`prompt_context` collects what the memory knows at the moment a question is asked:

- `question`: the text and the clock (`asked_at_s`);
- `resolved`: the road user and moment the memory resolved, and how (`resolve.Resolution`);
- `focus`: what the conversation was about before this question;
- `recent_turns`: the last `recent` turns in full (question, answer, road user, moment);
- `earlier_turns`: one line each for the turns before those, to keep the prompt short;
- `entities`: every road user mentioned so far, with the turns that mentioned it;
- `scene_now`: the snapshot at the clock, and `scene_at_question`: at the resolved moment;
- `update`: what changed since the previous turn (`snapshot.update_message`), or None;
- `events_since_last_turn`: the drive's events between the previous turn and now.
"""

from __future__ import annotations

from xtalk.memory.snapshot import Snapshot
from xtalk.memory.state import ConversationMemory


def prompt_context(memory: ConversationMemory, text: str, clock_frame: int, resolution: dict,
                   now: Snapshot, at_question: Snapshot, update: str | None,
                   events: list[dict], recent: int = 3) -> dict:
    turns = memory.turns
    s = memory.seconds
    last_frame = turns[-1].asked_frame if turns else -1
    return {
        "question": {"text": text, "asked_at_s": s(clock_frame)},
        "resolved": {**resolution, "seconds": s(resolution.get("frame"))},
        "focus": {
            "agent_id": memory.focus.agent_id,
            "seconds": s(memory.focus.frame),
            "category": memory.focus.category,
            "subcategory": memory.focus.subcategory,
        },
        "recent_turns": [
            {"question": t.text, "answer": t.answer, "agent_id": t.agent_id,
             "seconds": s(t.frame), "asked_at_s": s(t.asked_frame)}
            for t in turns[-recent:]
        ],
        "earlier_turns": [
            f"[{s(t.asked_frame)}s] {t.text} -> about "
            f"{'Agent ' + str(t.agent_id) if t.agent_id is not None else 'the ego'} at {s(t.frame)}s"
            for t in turns[:-recent]
        ],
        "entities": {str(agent): {"mentioned_in_turns": idx} for agent, idx in memory.mentions.items()},
        "scene_now": now.summary(),
        "scene_at_question": at_question.summary(),
        "update": update,
        "events_since_last_turn": [e for e in events if last_frame < e["frame"] <= clock_frame],
    }
