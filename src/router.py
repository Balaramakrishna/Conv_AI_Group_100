"""Rule-based routing: decide the next action and rewrite follow-ups (workflow steps 3-4).

The router only reads session state. The orchestrator applies the state changes.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from src.followup import refers_back, rewrite as rewrite_follow_up
from src.session import Session

MAX_CLARIFY_ATTEMPTS = 2
MAX_FOLLOWUP_WORDS = 14


@dataclass(frozen=True)
class Service:
    id: str
    name: str
    kind: str  # "primary" replaces the active service; "topic" only fills it when none is set
    blurb: str
    patterns: tuple[re.Pattern, ...]


def _svc(id: str, name: str, kind: str, blurb: str, *patterns: str) -> Service:
    return Service(id, name, kind, blurb, tuple(re.compile(p, re.I) for p in patterns))


# Order is priority: the first matching primary service wins.
SERVICES: tuple[Service, ...] = (
    _svc("learners_licence", "Learner's licence", "primary",
         "apply, test, lost or expired learner's licence",
         r"\blearner['’]?s?\b(?:\s+(?:driving\s+)?(?:licen[cs]e|permit|dl))?",
         r"\blearning\s+(?:licen[cs]e|permit)\b"),
    _svc("ownership_transfer", "Transfer of vehicle ownership", "primary",
         "sold or passed-on vehicle",
         r"\btransfer\w*\b[^.?!]{0,40}\bownership\b",
         r"\bownership\b[^.?!]{0,40}\btransfer",
         r"\b(?:sold|selling|sell)\b[^.?!]{0,30}\b(?:vehicle|car|bike|scooter|motorcycle)\b",
         r"\bnew\s+owner\b", r"\bchange\s+(?:of\s+)?owner\w*"),
    _svc("hypothecation", "Hypothecation (vehicle loan)", "primary",
         "add, continue or terminate a loan endorsement",
         r"\bhypothecat\w*", r"\b(?:vehicle|bank|car|bike)\s+loan\b", r"\bfinancier\b"),
    _svc("noc", "No Objection Certificate (NOC)", "primary",
         "NOC for moving a vehicle to another state",
         r"\bnoc\b", r"\bno[- ]objection\b"),
    _svc("vehicle_tax", "Motor vehicle tax", "primary",
         "tax components, payment, failed or pending transactions",
         r"\b(?:motor\s+vehicle|mv|road|vehicle|green|environment|additional\s+mv)\s+tax\b",
         r"\broadtax\b"),
    _svc("driving_licence", "Driving licence", "primary",
         "new, renewal, duplicate, address change, driving test, IDP",
         r"\bdriv(?:ing|er)(?:['’]?s)?\s+(?:licen[cs]e|permit|test|skill\w*)",
         r"\blicen[cs]e\b", r"\bdl\b", r"\bsarathi\b", r"\bidp\b", r"\bdiplomat\w*", r"\bbadge\b"),
    _svc("vehicle_permit", "Vehicle permit", "primary",
         "apply for or renew a permit",
         r"\bpermits?\b"),
    _svc("vehicle_registration", "Vehicle registration (RC)", "primary",
         "registration certificate, changes to an application, mobile number",
         r"\bregistration\b", r"\brc\b", r"\bvahan\b", r"\bregn?\b"),
    _svc("appointment", "Appointments", "topic",
         "book, reschedule, cancel or reprint a slot",
         r"\bappointments?\b", r"\bslots?\b"),
    _svc("fee_payment", "Fee payment", "topic",
         "pay a fee, reprint a receipt, failed or pending payment",
         r"\bfee\s+(?:payment|receipt)s?\b", r"\bpay(?:ing)?\s+(?:the\s+|my\s+|a\s+)?fees?\b",
         r"\bpayment\s+(?:failed|pending|slip|receipt|gateway)\b",
         r"\bamount\s+(?:deducted|debited)\b", r"\brefund\b[^.?!]{0,30}\bcancel\w*",
         r"\bcancel\w*\b[^.?!]{0,30}\brefund\b"),
    _svc("document_upload", "Document upload", "topic",
         "upload or re-upload documents, photo and signature",
         r"\bupload\w*", r"\bre-?upload\w*", r"\bscanned\s+documents?\b"),
    _svc("application_status", "Application status", "topic",
         "check or track an application",
         r"\bapplication\s+(?:status|number|no\.?)\b", r"\btrack\w*\b", r"\bstatus\b"),
)
SERVICE_BY_ID = {s.id: s for s in SERVICES}

# Single-word names used for typo tolerance when no pattern matched.
_FUZZY_VOCAB = {
    "licence": "driving_licence", "license": "driving_licence",
    "registration": "vehicle_registration", "hypothecation": "hypothecation",
    "permit": "vehicle_permit", "appointment": "appointment", "learner": "learners_licence",
}

_OTHER_TOPIC = re.compile(
    r"\b(?:passport|aadhaar|aadhar|pan\s+card|voter|ration\s+card|visa|pension|scholarship"
    r"|(?:birth|death|marriage)\s+certificate|income\s+tax|gst|itr|property\s+tax"
    r"|tax\s+refund|refund\s+of\s+tax|electricity)\b", re.I)

_ASPECT = re.compile(
    r"\b(?:fees?|cost|costs|charges?|price|how\s+much|how\s+long|how\s+many\s+days|duration"
    r"|time|timeline|processing|days|valid(?:ity)?|expire[sd]?|expiry|documents?|papers?|proof"
    r"|eligib\w+|requirements?|required|steps?|procedure|process|apply|applying|application"
    r"|renew\w*|duplicate|where|online|offline|deadline|penalty|age)\b", re.I)
_FOLLOWUP_START = re.compile(r"^\s*(?:and|also|then|what\s+about|how\s+about|what\s+if|ok(?:ay)?,?\s+and)\b", re.I)

_GREET = r"(?:hi+|hello|hey|namaste|namaskar|hola|good\s+(?:morning|afternoon|evening))"
_SMALLTALK = (
    ("greeting", re.compile(rf"^\W*{_GREET}\W*(?:there|bot|assistant)?\W*$", re.I)),
    ("thanks", re.compile(r"^\W*(?:(?:ok(?:ay)?|great|many)\s+)?(?:thanks?|thank\s+you|thx|cheers)(?:\s+(?:a\s+lot|so\s+much))?\W*$", re.I)),
    ("bye", re.compile(r"^\W*(?:bye|goodbye|see\s+you|good\s*night|that['’]?s\s+all)\W*$", re.I)),
    ("help", re.compile(r"^\W*(?:help|what\s+can\s+you\s+do|who\s+are\s+you|what\s+do\s+you\s+do|how\s+does\s+this\s+work)\W*$", re.I)),
)
_GREET_PREFIX = re.compile(rf"^\W*{_GREET}\b[\s,!.:-]*", re.I)

_FILLER = {"for", "my", "the", "a", "an", "is", "it", "its", "it's", "about", "i", "mean", "meant",
           "please", "to", "of", "s", "regarding", "ok", "okay", "yes", "and", "one", "that", "this",
           "licence", "license", "im", "i'm", "asking", "was"}


@dataclass
class Hit:
    service: Service
    span: tuple[int, int] | None  # None when found by fuzzy match
    fuzzy: bool = False


@dataclass
class Route:
    action: str                 # "answer" | "clarify" | "decline" | "greeting"
    intent: str                 # why this action: see router.route
    query: str = ""             # text sent to retrieval
    service: str | None = None  # service id to make active
    rewritten: bool = False
    reason: str = ""
    pending_question: str | None = None


def menu_text() -> str:
    return "\n".join(f"  - {s.name}: {s.blurb}" for s in SERVICES)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9'’]+", text.lower())


def find_services(text: str) -> list[Hit]:
    hits = []
    for svc in SERVICES:
        for pat in svc.patterns:
            m = pat.search(text)
            if m:
                hits.append(Hit(svc, m.span()))
                break
    if hits:
        return hits
    for token in _words(text):
        if len(token) < 6:
            continue
        close = difflib.get_close_matches(token, _FUZZY_VOCAB, n=1, cutoff=0.84)
        if close:
            return [Hit(SERVICE_BY_ID[_FUZZY_VOCAB[close[0]]], None, fuzzy=True)]
    return []


def needs_context(text: str) -> bool:
    if len(_words(text)) > MAX_FOLLOWUP_WORDS:
        return False
    return bool(_FOLLOWUP_START.match(text) or _ASPECT.search(text))


def _is_bare_reply(text: str, hit: Hit) -> bool:
    if hit.span is None:
        return len(_words(text)) <= 3
    remainder = text[:hit.span[0]] + " " + text[hit.span[1]:]
    return all(w in _FILLER for w in _words(remainder))


def classify_smalltalk(text: str) -> str | None:
    for intent, pattern in _SMALLTALK:
        if pattern.match(text):
            return intent
    return None


def route(text: str, session: Session) -> Route:
    intent = classify_smalltalk(text)
    if intent:
        return Route("greeting", intent, reason="small talk")

    text = _GREET_PREFIX.sub("", text, count=1).strip() or text
    hits = find_services(text)
    primary = next((h for h in hits if h.service.kind == "primary"), None)
    topic = next((h for h in hits if h.service.kind == "topic"), None)
    hit = primary or topic
    pending = session.pending_question
    active = SERVICE_BY_ID.get(session.active_service) if session.active_service else None

    if pending:
        if hit and _is_bare_reply(text, hit):
            return Route("answer", "clarify_reply", f"{hit.service.name}: {pending}",
                         hit.service.id, True, "clarification answered")
        if not hit and not _OTHER_TOPIC.search(text) and len(_words(text)) <= 6:
            if session.clarify_attempts >= MAX_CLARIFY_ATTEMPTS:
                return Route("decline", "clarify_limit", reason="no service after repeated clarification")
            return Route("clarify", "clarify_retry", reason="reply named no supported service",
                         pending_question=pending)

    if hit:
        if hit.service.kind == "topic" and active and active.kind == "primary":
            return Route("answer", "topic_in_context", f"{active.name}: {text}",
                         active.id, True, f"topic '{hit.service.name}' kept under active service")
        return Route("answer", "service_named", text, hit.service.id, False,
                     "service named" + (" (fuzzy match)" if hit.fuzzy else ""))

    if _OTHER_TOPIC.search(text):
        return Route("answer", "other_topic", text, None, False,
                     "unsupported topic sent to retrieval so the score threshold decides")

    if needs_context(text) or refers_back(text):
        if active:
            query = rewrite_follow_up(text, active.name, session.topic_question())
            return Route("answer", "follow_up", query, active.id, True,
                         "follow-up rewritten with active service and topic question")
        return Route("clarify", "needs_service", reason="no service in text or state",
                     pending_question=text)

    return Route("answer", "standalone", text, None, False, "no service named, not a follow-up")
