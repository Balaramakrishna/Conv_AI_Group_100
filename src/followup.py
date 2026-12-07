"""Follow-up detection and rewriting for multi-turn questions (FR-5).

Retrieval embeds one query at a time, so "and what about the fee?" on its own finds
nothing useful. router.py calls these helpers when the active service is known:

  refers_back(text)  -> True if the text points back with "it", "this", "that", ...
  rewrite(text, service_name, topic_question)
                     -> "<Service>: <text> (follow-up to: <topic question>)"

Example, after "How do I renew my driving licence?":
  "and if it expired more than a year ago?"
  -> "Driving licence: if it expired more than a year ago? (follow-up to: How do I renew my driving licence?)"
"""
from __future__ import annotations

import re

# Linking words at the start that carry no meaning once the context is added.
_LEADING_LINKS = re.compile(r"^\s*(?:(?:and|also|so|then|ok(?:ay)?|but)\b[\s,]*)+", re.I)
# Words that only make sense with an earlier turn.
_BACK_REFERENCE = re.compile(r"\b(?:it|its|it['’]s|this|that|these|those|same)\b", re.I)


def refers_back(text: str) -> bool:
    return bool(_BACK_REFERENCE.search(text))


def rewrite(text: str, service_name: str, topic_question: str | None) -> str:
    core = _LEADING_LINKS.sub("", text).strip() or text.strip()
    query = f"{service_name}: {core}"
    if topic_question and topic_question.strip().lower() != core.lower():
        query += f" (follow-up to: {topic_question})"
    return query
