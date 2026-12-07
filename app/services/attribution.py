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


# A model sometimes joins two of the user's sentences and drops the one in
# between. We accept that, but only if every piece is the user's own words and
# long enough to mean something, so "yes" + "ok" can't be stitched into a fact.
MIN_WORDS_SINGLE = 2
MIN_WORDS_PER_PIECE = 3
_PIECE_BREAK = re.compile(r"(?<=[.!?])\s+|\s*(?:\.\.\.|…)\s*")


def evidence_pieces(evidence: str) -> list[str]:
    return [p for p in _PIECE_BREAK.split(evidence) if normalise(p)]


def evidence_problem(evidence: str, messages: Sequence[Message]) -> str | None:
    """None if the evidence is the user's own words, else the reason it isn't.

    Either one verbatim quote from a user message, or several sentences that
    are each verbatim from user messages and at least MIN_WORDS_PER_PIECE words.
    """
    if not normalise(evidence):
        return "no evidence quote"
    users = user_texts(messages)
    if quote_in(evidence, users):
        if len(normalise(evidence).split()) < MIN_WORDS_SINGLE:
            return "evidence too short"
        return None
    pieces = evidence_pieces(evidence)
    if len(pieces) > 1 and all(quote_in(p, users) for p in pieces):
        if any(len(normalise(p).split()) < MIN_WORDS_PER_PIECE for p in pieces):
            return "evidence stitched from fragments too short to mean anything"
        return None
    if quote_in(evidence, assistant_texts(messages)) or any(
        quote_in(p, assistant_texts(messages)) and not quote_in(p, users) for p in pieces
    ):
        return "evidence only in an assistant message"
    return "evidence not found in the user's messages"


def detect_account_sharing(messages: Sequence[Message]) -> bool:
    return any(p.search(text) for text in user_texts(messages) for p in _ACCOUNT_SHARING)


def subject_problem(subject: str) -> str | None:
    if subject == "user":
        return None
    return f"about {'a fictional character' if subject == 'fiction' else 'someone else'}, not the user"
