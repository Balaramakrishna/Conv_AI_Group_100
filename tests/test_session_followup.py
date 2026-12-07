"""Session state and multi-turn follow-up tests (FR-4, FR-5): session.py, followup.py.

Retrieval and generation are stubbed, so these run without the index, model or API key.
Run:  python -m pytest tests/test_session_followup.py -v
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.followup import refers_back, rewrite
from src.orchestrator import Orchestrator
from src.session import MAX_TURNS, Session, SessionStore

RENEW = "How do I renew my driving licence?"


@dataclass
class Chunk:
    chunk_id: str = "doc::p1::c0"
    doc_id: str = "doc"
    title: str = "Parivahan FAQ"
    section: str = "Licence"
    text: str = "text"
    score: float = 0.8


@dataclass
class Answer:
    text: str
    cited_ids: list
    grounded: bool = True


class Pipeline:
    def __init__(self):
        self.queries = []

    def retrieve(self, query, k=4, min_score=0.0):
        self.queries.append(query)
        return [Chunk()]

    def generate(self, question, chunks):
        return Answer("Stub answer.", [chunks[0].chunk_id])

    def validate(self, ans, chunks):
        return ans


@pytest.fixture
def make(tmp_path):
    def _make(session_dir=None):
        p = Pipeline()
        store = SessionStore(session_dir) if session_dir else None
        orch = Orchestrator(p.retrieve, p.generate, p.validate, store=store,
                            log_path=tmp_path / "turns.jsonl", top_k=4, min_score=0.30)
        return orch, p
    return _make


# ------------------------------------------------------------ follow-up continuity

def test_follow_up_carries_service_and_topic_question(make):
    orch, p = make()
    orch.handle("s", RENEW)
    reply = orch.handle("s", "and what about the fee?")
    assert reply.action == "answer" and reply.debug["intent"] == "follow_up"
    assert p.queries[-1] == f"Driving licence: what about the fee? (follow-up to: {RENEW})"


def test_condition_follow_up_keeps_the_renewal_context(make):
    orch, p = make()
    orch.handle("s", RENEW)
    orch.handle("s", "and if it expired more than a year ago?")
    assert p.queries[-1] == ("Driving licence: if it expired more than a year ago? "
                             f"(follow-up to: {RENEW})")


def test_chain_of_follow_ups_keeps_the_original_question(make):
    orch, p = make()
    orch.handle("s", RENEW)
    orch.handle("s", "What documents are needed?")
    orch.handle("s", "And how long does it take?")
    assert p.queries[-1] == f"Driving licence: how long does it take? (follow-up to: {RENEW})"


def test_back_reference_without_aspect_word_is_a_follow_up(make):
    # "Can I do this from another state?" has no aspect word, only "this" points back.
    orch, p = make()
    orch.handle("s", RENEW)
    reply = orch.handle("s", "Can I do this from another state?")
    assert reply.debug["intent"] == "follow_up"
    assert p.queries[-1].startswith("Driving licence: Can I do this from another state?")


# ------------------------------------------------------------------ negative cases

def test_follow_up_in_a_new_session_asks_to_clarify(make):
    orch, p = make()
    reply = orch.handle("s", "and what about the fee?")
    assert reply.action == "clarify" and p.queries == []


def test_back_reference_in_a_new_session_asks_to_clarify(make):
    orch, p = make()
    assert orch.handle("s", "Can I do this from another state?").action == "clarify"
    assert p.queries == []


def test_new_service_is_not_rewritten_and_becomes_the_topic(make):
    orch, p = make()
    orch.handle("s", RENEW)
    tax = "How do I pay motor vehicle tax online?"
    reply = orch.handle("s", tax)
    assert reply.debug["intent"] == "service_named" and p.queries[-1] == tax
    orch.handle("s", "and what about the penalty?")
    assert p.queries[-1] == f"Motor vehicle tax: what about the penalty? (follow-up to: {tax})"


def test_reset_forgets_the_topic(make, tmp_path):
    orch, p = make(tmp_path / "sessions")
    orch.handle("s", RENEW)
    assert (tmp_path / "sessions" / "s.json").is_file()
    orch.reset("s")
    assert not (tmp_path / "sessions" / "s.json").exists()
    assert orch.handle("s", "and what about the fee?").action == "clarify"


# ------------------------------------------------------------- saved session state

def test_session_resumes_after_restart(make, tmp_path):
    folder = tmp_path / "sessions"
    first, _ = make(folder)
    first.handle("demo", RENEW)

    second, p = make(folder)  # a new orchestrator = the app was restarted
    second.handle("demo", "and what about the fee?")
    assert p.queries[-1] == f"Driving licence: what about the fee? (follow-up to: {RENEW})"


def test_saved_session_holds_masked_text_only(make, tmp_path):
    orch, _ = make(tmp_path / "sessions")
    orch.handle("s", "My number is 9876543210. " + RENEW)
    saved = (tmp_path / "sessions" / "s.json").read_text(encoding="utf-8")
    assert "9876543210" not in saved and "[PHONE]" in saved
    assert json.loads(saved)["active_service"] == "driving_licence"


def test_damaged_session_file_starts_fresh(tmp_path):
    (tmp_path / "s.json").write_text("{not json", encoding="utf-8")
    session = SessionStore(tmp_path).get("s")
    assert session.active_service is None and not session.turns


def test_only_the_last_turns_are_kept_after_reload(tmp_path):
    store = SessionStore(tmp_path)
    s = store.get("s")
    for i in range(MAX_TURNS + 3):
        s.add_turn(f"q{i}", f"q{i}", "answer", "service_named")
    store.save(s)
    turns = SessionStore(tmp_path).get("s").turns
    assert len(turns) == MAX_TURNS and turns[0].user_text == "q3"


# --------------------------------------------------------------- helper functions

def test_rewrite_drops_linking_words_and_skips_duplicate_context():
    assert rewrite("And also, the fee?", "Driving licence", None) == "Driving licence: the fee?"
    assert rewrite(RENEW, "Driving licence", RENEW) == f"Driving licence: {RENEW}"


@pytest.mark.parametrize("text,expected", [
    ("Is it free?", True), ("Can I do that online?", True), ("Where is the RTO?", False),
])
def test_refers_back(text, expected):
    assert refers_back(text) is expected


def test_topic_question_ignores_follow_ups_and_other_services():
    s = Session("s", active_service="driving_licence")
    s.add_turn(RENEW, RENEW, "answer", "service_named")
    s.add_turn("fee?", "Driving licence: fee?", "answer", "follow_up")
    assert s.topic_question() == RENEW
    s.active_service = "vehicle_tax"
    assert s.topic_question() is None
