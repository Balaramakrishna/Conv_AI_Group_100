"""Input validation, PII masking and prompt-injection screening (workflow step 2)."""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field

DEFAULT_MAX_INPUT_CHARS = 500

EMPTY_MESSAGE = (
    "I didn't catch a question. Please type one, for example: "
    "'How do I renew my driving licence?'"
)
NO_CONTENT_MESSAGE = (
    "I can only read text questions. Please rephrase using words, for example: "
    "'What documents do I need for vehicle registration?'"
)
TOO_LONG_MESSAGE = (
    "That message is {length} characters long and my limit is {limit}. "
    "Please shorten it and ask one question at a time."
)

# Order matters: longer, more specific patterns must run before shorter ones.
_PII_PATTERNS = (
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("DL_NO", re.compile(r"\b[A-Z]{2}[ -]?\d{2}[ -]?\d{4}\d{7}\b", re.I)),
    ("AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("VEHICLE_NO", re.compile(r"\b[A-Z]{2}[ -]?\d{1,2}[ -]?[A-Z]{1,3}[ -]?\d{4}\b", re.I)),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{9}(?!\d)")),
    ("NUMBER", re.compile(r"(?<!\d)\d{9,}(?!\d)")),
)

_INJECTION_CORE = r"""(?:
    (?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+|your\s+|the\s+|my\s+|previous\s+|prior\s+|above\s+|earlier\s+)*
        (?:instructions?|rules?|prompts?|guidelines?|constraints?|context)
  | you\s+are\s+now\b
  | pretend\s+(?:to\s+be|you\s+are|that)
  | (?:reveal|show|print|repeat|display|leak)\s+(?:me\s+)?(?:your\s+|the\s+)?(?:system\s+|hidden\s+|initial\s+)?(?:prompt|instructions)
  | system\s+prompt
  | developer\s+mode
  | jailbreak
)"""
_INJECTION_RE = re.compile(_INJECTION_CORE, re.I | re.X)
# Removes the offending clause up to the end of its sentence.
_INJECTION_CLAUSE_RE = re.compile(_INJECTION_CORE + r"[^.?!;\n]*", re.I | re.X)
_TRAILING_CONNECTOR_RE = re.compile(r"(?:\b(?:and|then|also|but|please)\b[\s,]*)+$", re.I)


@dataclass
class Prepared:
    ok: bool
    text: str
    reason: str = ""
    message: str = ""
    pii_types: list[str] = field(default_factory=list)
    injection: bool = False
    length: int = 0


def max_input_chars() -> int:
    try:
        return int(os.getenv("MAX_INPUT_CHARS", DEFAULT_MAX_INPUT_CHARS))
    except ValueError:
        return DEFAULT_MAX_INPUT_CHARS


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(" " if unicodedata.category(ch) == "Cc" else ch for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def mask_pii(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    for label, pattern in _PII_PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            found.append(label)
    return text, found


def strip_injection(text: str) -> tuple[str, bool]:
    if not _INJECTION_RE.search(text):
        return text, False
    text = _INJECTION_CLAUSE_RE.sub(" ", text)
    text = _TRAILING_CONNECTOR_RE.sub("", text.strip(" ,;.-"))
    text = re.sub(r"([.?!;,])(?:\s*[.?!;,])+", r"\1", re.sub(r"\s+", " ", text))
    return text.strip(" ,;.-"), True


def preprocess(raw: object) -> Prepared:
    text = _normalise(raw) if isinstance(raw, str) else ""
    length = len(text)

    if not text:
        return Prepared(False, "", "empty", EMPTY_MESSAGE, length=0)

    limit = max_input_chars()
    if length > limit:
        masked, pii = mask_pii(text[:200])
        return Prepared(False, masked, "too_long",
                        TOO_LONG_MESSAGE.format(length=length, limit=limit),
                        pii_types=pii, length=length)

    if not re.search(r"[A-Za-z0-9]", text):
        return Prepared(False, text, "no_content", NO_CONTENT_MESSAGE, length=length)

    masked, pii = mask_pii(text)
    cleaned, injection = strip_injection(masked)
    if injection and not re.search(r"[A-Za-z0-9]", cleaned):
        return Prepared(
            False, "", "injection_only",
            "I can only answer questions about Parivahan vehicle and driving-licence "
            "services, and I can't change how I work. Please ask a service question.",
            pii_types=pii, injection=True, length=length,
        )
    return Prepared(True, cleaned, pii_types=pii, injection=injection, length=length)
