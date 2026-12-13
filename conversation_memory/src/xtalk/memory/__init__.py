"""Conversation memory: state across turns, reference resolution, snapshots and the prompt hand-off."""

from xtalk.memory.resolve import Resolution, resolve
from xtalk.memory.state import ConversationMemory, Focus, Turn

__all__ = ["ConversationMemory", "Focus", "Resolution", "Turn", "resolve"]
