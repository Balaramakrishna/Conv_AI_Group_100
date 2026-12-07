"""Per-conversation state for the L1-L3 workflow (not an L5 memory capability).

Each session remembers the active service, a pending clarify question, how many
clarifies were asked and the last MAX_TURNS turns. SessionStore can save each
session as a JSON file so a conversation survives an app restart (FR-4).
Only masked text reaches this module: the orchestrator passes preprocess() output.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

MAX_TURNS = 6


@dataclass
class Turn:
    user_text: str
    query: str
    action: str
    service: str | None
    intent: str | None = None  # router intent, e.g. "service_named" or "follow_up"


@dataclass
class Session:
    session_id: str
    active_service: str | None = None
    pending_question: str | None = None
    clarify_attempts: int = 0
    turns: deque = field(default_factory=lambda: deque(maxlen=MAX_TURNS))

    def add_turn(self, user_text: str, query: str, action: str, intent: str | None = None) -> None:
        self.turns.append(Turn(user_text, query, action, self.active_service, intent))

    def clear_pending(self) -> None:
        self.pending_question = None
        self.clarify_attempts = 0

    def topic_question(self) -> str | None:
        """The question that set the current topic, used as context for follow-ups.

        Newest first, it is the last answered turn about the active service that was
        not itself a follow-up. So in a chain of follow-ups the context stays the
        original question instead of growing with every turn.
        """
        for turn in reversed(self.turns):
            if (turn.action == "answer" and turn.service == self.active_service
                    and turn.intent != "follow_up"):
                return turn.query
        return None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["turns"] = [asdict(t) for t in self.turns]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        turns = deque((Turn(**t) for t in data.get("turns", [])), maxlen=MAX_TURNS)
        return cls(data["session_id"], data.get("active_service"), data.get("pending_question"),
                   data.get("clarify_attempts", 0), turns)


class SessionStore:
    """One Session per id. With a folder, each session is also saved as <folder>/<id>.json."""

    def __init__(self, folder: str | Path | None = None) -> None:
        self.folder = Path(folder) if folder else None
        self._sessions: dict[str, Session] = {}

    def get(self, session_id: str) -> Session:
        if session_id not in self._sessions:
            self._sessions[session_id] = self._load(session_id) or Session(session_id)
        return self._sessions[session_id]

    def save(self, session: Session) -> None:
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        self._path(session.session_id).write_text(json.dumps(session.to_dict(), indent=2),
                                                  encoding="utf-8")

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        if self.folder is not None:
            self._path(session_id).unlink(missing_ok=True)

    def _load(self, session_id: str) -> Session | None:
        if self.folder is None or not self._path(session_id).is_file():
            return None
        try:
            return Session.from_dict(json.loads(self._path(session_id).read_text(encoding="utf-8")))
        except (ValueError, KeyError, TypeError):
            return None  # a damaged file must not crash the chat: start a fresh session

    def _path(self, session_id: str) -> Path:
        safe = "".join(c for c in session_id if c.isalnum() or c in "-_") or "default"
        return self.folder / f"{safe}.json"
