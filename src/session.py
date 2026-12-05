"""Per-conversation state for the L1-L3 workflow (not an L5 memory capability)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

MAX_TURNS = 6


@dataclass
class Turn:
    user_text: str
    query: str
    action: str
    service: str | None


@dataclass
class Session:
    session_id: str
    active_service: str | None = None
    pending_question: str | None = None
    clarify_attempts: int = 0
    turns: deque = field(default_factory=lambda: deque(maxlen=MAX_TURNS))

    def add_turn(self, user_text: str, query: str, action: str) -> None:
        self.turns.append(Turn(user_text, query, action, self.active_service))

    def clear_pending(self) -> None:
        self.pending_question = None
        self.clarify_attempts = 0


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def get(self, session_id: str) -> Session:
        if session_id not in self._sessions:
            self._sessions[session_id] = Session(session_id)
        return self._sessions[session_id]

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
