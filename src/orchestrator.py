"""Conversation orchestrator: the goal-and-action loop (workflow steps 1-4 and 8).

handle() is the single entry point used by the CLI and by Counter 4's scenario runner.
Retrieval (Counter 1), generation and validation (Counter 2) are injected so this module
can be unit-tested with stubs and so the real modules are only imported when needed.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from src.preprocess import preprocess
from src.router import Route, menu_text, route as route_input
from src.session import Session, SessionStore

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TURN_LOG = REPO_ROOT / "evidence" / "logs" / "turns.jsonl"
DEFAULT_TOP_K = 4
DEFAULT_MIN_SCORE = 0.30

GREETING_TEXT = (
    "Hello! I answer questions about Parivahan vehicle and driving-licence services, "
    "using the Parivahan FAQ. I can help with:\n{menu}\n"
    "Ask a question, for example: 'How do I renew my driving licence?'"
)
THANKS_TEXT = "You're welcome. Ask another question whenever you like."
BYE_TEXT = "Goodbye. Type /quit to close the app."
CLARIFY_TEXT = (
    "Which service is your question about? I can help with:\n{menu}\n"
    "Just type the service name, for example 'driving licence'."
)
CLARIFY_RETRY_TEXT = (
    "I still couldn't match that to a service I cover. Please pick one of these:\n{menu}"
)
CLARIFY_LIMIT_TEXT = (
    "I couldn't work out which service you mean, so I'll stop guessing. "
    "I can help with:\n{menu}\nAsk a complete question, such as "
    "'What is the fee for driving licence renewal?'."
)
NO_COVERAGE_TEXT = (
    "I couldn't find this in the Parivahan FAQ I have, so I won't guess. "
    "I can help with:\n{menu}\n"
    "For anything else, please contact your State Transport Department / local RTO "
    "or the official Parivahan portal."
)
UNVERIFIED_TEXT = (
    "I found related FAQ text but couldn't produce an answer I can back with a "
    "verified citation, so I'm not going to guess. Please rephrase, or contact your "
    "local RTO / the official Parivahan portal."
)
ERROR_TEXT = (
    "Something went wrong while looking that up, so I can't answer right now. "
    "Please try again in a moment."
)


@dataclass
class Reply:
    text: str
    action: str  # "answer", "clarify", "decline", "invalid", "greeting"
    sources: list[str] = field(default_factory=list)
    debug: dict = field(default_factory=dict)


def _load_pipeline():
    from src import generator, retriever, validator
    # Build the LLM client once; generator.answer() would otherwise reload it on every question.
    client = generator.make_client()

    def generate(question, chunks):
        return generator.answer(question, chunks, client=client)

    return retriever.search, generate, validator.validate


class Orchestrator:
    def __init__(self, retrieve=None, generate=None, validate=None, store: SessionStore | None = None,
                 log_path: str | Path | None = None, top_k: int | None = None,
                 min_score: float | None = None):
        self._fns = (retrieve, generate, validate) if retrieve and generate and validate else None
        self.store = store or SessionStore()
        self.log_path = REPO_ROOT / Path(log_path or os.getenv("TURN_LOG_PATH") or DEFAULT_TURN_LOG)
        self.top_k = top_k or int(os.getenv("TOP_K", DEFAULT_TOP_K))
        self.min_score = DEFAULT_MIN_SCORE if min_score is None else min_score
        if min_score is None and os.getenv("MIN_SCORE"):
            self.min_score = float(os.environ["MIN_SCORE"])

    def _pipeline(self):
        if self._fns is None:
            self._fns = _load_pipeline()
        return self._fns

    def reset(self, session_id: str) -> None:
        self.store.reset(session_id)

    def handle(self, session_id: str, user_text: str) -> Reply:
        started = time.perf_counter()
        session = self.store.get(session_id)
        prep = preprocess(user_text)
        debug = {"input_chars": prep.length, "pii_types": prep.pii_types,
                 "injection_flagged": prep.injection}
        route: Route | None = None

        if not prep.ok:
            action = "decline" if prep.reason == "injection_only" else "invalid"
            debug["reason"] = prep.reason
            reply = Reply(prep.message, action, [], debug)
        else:
            route = route_input(prep.text, session)
            debug.update(intent=route.intent, route_reason=route.reason, query=route.query or None,
                         rewritten=route.rewritten, service=route.service,
                         active_service_before=session.active_service)
            reply = self._act(route, session, debug)
            self._update_state(route, reply, session, prep.text)
            self.store.save(session)

        debug["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        self._log_turn(session_id, prep, route, reply)
        return reply

    def _act(self, route: Route, session: Session, debug: dict) -> Reply:
        menu = menu_text()
        if route.action == "greeting":
            text = {"thanks": THANKS_TEXT, "bye": BYE_TEXT}.get(route.intent, GREETING_TEXT)
            return Reply(text.format(menu=menu), "greeting", [], debug)
        if route.action == "clarify":
            template = CLARIFY_RETRY_TEXT if route.intent == "clarify_retry" else CLARIFY_TEXT
            return Reply(template.format(menu=menu), "clarify", [], debug)
        if route.action == "decline":
            return Reply(CLARIFY_LIMIT_TEXT.format(menu=menu), "decline", [], debug)
        return self._answer(route, debug)

    def _answer(self, route: Route, debug: dict) -> Reply:
        retrieve, generate, validate = self._pipeline()
        menu = menu_text()
        debug["min_score"] = self.min_score

        try:
            # min_score=0.0 so below-threshold scores still reach the log; the cut-off is applied here.
            chunks = retrieve(route.query, k=self.top_k, min_score=0.0)
        except Exception as exc:
            debug["error"] = f"retrieval: {type(exc).__name__}: {exc}"
            return Reply(ERROR_TEXT, "decline", [], debug)

        debug["retrieved"] = [(c.chunk_id, round(c.score, 3)) for c in chunks]
        debug["top_score"] = round(max((c.score for c in chunks), default=0.0), 3)
        kept = [c for c in chunks if c.score >= self.min_score]
        if not kept:
            return Reply(NO_COVERAGE_TEXT.format(menu=menu), "decline", [], debug)

        try:
            ans = validate(generate(route.query, kept), kept)
        except Exception as exc:
            debug["error"] = f"generation: {type(exc).__name__}: {exc}"
            return Reply(ERROR_TEXT, "decline", [], debug)

        debug["cited_ids"] = list(ans.cited_ids)
        debug["grounded"] = ans.grounded
        debug["generator_status"] = getattr(ans, "status", None)
        if not ans.grounded:
            if debug["generator_status"] in ("refused", "no_context"):
                return Reply(NO_COVERAGE_TEXT.format(menu=menu), "decline", [], debug)
            return Reply(UNVERIFIED_TEXT, "decline", [], debug)

        by_id = {c.chunk_id: c for c in kept}
        sources = list(dict.fromkeys(ans.cited_ids))
        lines = []
        for cid in sources:
            c = by_id.get(cid)
            lines.append(f"  - [{cid}] {c.title} / {c.section}" if c else f"  - [{cid}]")
        return Reply(f"{ans.text}\n\nSources:\n" + "\n".join(lines), "answer", sources, debug)

    @staticmethod
    def _update_state(route: Route, reply: Reply, session: Session, user_text: str) -> None:
        if route.action == "clarify":
            session.pending_question = route.pending_question
            session.clarify_attempts = session.clarify_attempts + 1 if route.intent == "clarify_retry" else 1
        elif route.action in ("answer", "decline"):
            if route.service:
                session.active_service = route.service
            session.clear_pending()
        session.add_turn(user_text, route.query or user_text, reply.action, route.intent)

    def _log_turn(self, session_id: str, prep, route: Route | None, reply: Reply) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "session_id": session_id,
            "user_text_masked": prep.text[:200],
            "action": reply.action,
            "route": None if route is None else {"intent": route.intent, "query": route.query,
                                                   "service": route.service},
            "sources": reply.sources,
            "debug": reply.debug,
            "reply": reply.text,
        }
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            reply.debug["log_error"] = f"could not write {self.log_path}"


_default: Orchestrator | None = None


def handle(session_id: str, user_text: str) -> Reply:
    global _default
    if _default is None:
        _default = Orchestrator()
    return _default.handle(session_id, user_text)
