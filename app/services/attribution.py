"""Is a candidate memory really about the account holder, in their own words?

Plain Python rules; they don't trust the model's labels:
- the evidence must be a quote from a (non-redacted) user message, so facts
  that only appear in an assistant message are rejected;
- facts about third parties or fiction are rejected;
- if someone says they're using another person's account, nothing is stored.
"""

import re
from collections.abc import Sequence

from app.models import Message
from app.models.enums import Role

# "I'm using his account", "on my husband's account", "this is Emiko, Kenji's wife"
_ACCOUNT_SHARING = [
    re.compile(
        r"\b(using|on|from|logged in as|borrowing)\s+"
        r"(his|her|their|my\s+\w+'?s|[a-z]+'s)\s+(account|login|profile|phone|laptop)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bthis is\s+[A-Z][a-z]+\s*,\s*[A-Z][a-z]+'s\s+"
        r"(wife|husband|partner|son|daughter|mother|mom|mum|father|dad|friend|sister|brother)\b"
    ),
    re.compile(r"\b(not|isn't)\s+(really\s+)?(the\s+)?account\s+(owner|holder)\b", re.IGNORECASE),
]


def normalise(text: str) -> str:
    """Lowercase, keep only letters/digits, collapse spaces: tolerant of quote marks and punctuation."""
    return " ".join(re.sub(r"[^\w]+", " ", text.casefold()).split())


def user_texts(messages: Sequence[Message]) -> list[str]:
    return [m.content for m in messages if m.role == Role.USER and not m.redacted]


def assistant_texts(messages: Sequence[Message]) -> list[str]:
    return [m.content for m in messages if m.role == Role.ASSISTANT]


def quote_in(quote: str, texts: Sequence[str]) -> bool:
    needle = normalise(quote)
    return bool(needle) and any(needle in normalise(t) for t in texts)


def evidence_problem(evidence: str, messages: Sequence[Message]) -> str | None:
    """None if the evidence is a quote from a user message, else the reason it isn't."""
    if not normalise(evidence):
        return "no evidence quote"
    if quote_in(evidence, user_texts(messages)):
        return None
    if quote_in(evidence, assistant_texts(messages)):
        return "evidence only in an assistant message"
    return "evidence not found in the user's messages"


def detect_account_sharing(messages: Sequence[Message]) -> bool:
    return any(p.search(text) for text in user_texts(messages) for p in _ACCOUNT_SHARING)


def subject_problem(subject: str) -> str | None:
    if subject == "user":
        return None
    return f"about {'a fictional character' if subject == 'fiction' else 'someone else'}, not the user"
