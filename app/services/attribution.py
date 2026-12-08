"""Is a candidate memory really about the account holder, in their own words?

Plain Python rules; they don't trust the model's labels:
- the evidence must be a quote from a (non-redacted) user message, so facts
  that only appear in an assistant message are rejected;
- facts about third parties or fiction are rejected;
- if someone says they're using another person's account, nothing is stored;
- something the user only wants ("I'm looking for a designer role") is not
  stored as something they have ("Works as a designer").
"""

import re
from collections.abc import Sequence

from app.models import Message
from app.models.enums import Role
from app.services.topics import keywords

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


# --- wanting is not having -----------------------------------------------------------
# The user saying they want, seek or are considering something...
_WANTING = re.compile(
    r"\b(?:looking (?:for|to|into|at)|searching for|hunting for|(?:house|flat|job)[- ]?hunting|"
    r"appl(?:y|ying|ied) (?:to|for)|want(?:s|ed)? (?:to|a|an)|would (?:like|love) to|"
    r"i'd (?:like|love) to|hop(?:e|ing) to|trying to|thinking (?:about|of)|consider(?:ing)?|"
    r"plan(?:ning)? (?:to|on)|dream(?:ing)? of|aim(?:ing)? (?:to|for)|interested in|"
    r"saving (?:up )?(?:for|to))\b",
    re.IGNORECASE,
)
# ...a memory worded as a present fact...
_STATED_AS_FACT = re.compile(
    r"^\s*(?:works? (?:as|at|for|in)|is (?:a|an|the|employed|enrolled|based|studying|working|"
    r"living|renting)|lives? in|owns?|rents?|has (?:a|an|bought|moved|started|joined)|"
    r"stud(?:ies|ying)|attends?|runs?|moved to|bought|joined|started)\b",
    re.IGNORECASE,
)
# ...and not worded as a wish itself ("Is a candidate for ...", "Is an aspiring ...").
_WORDED_AS_WISH = re.compile(
    r"\b(?:look|search|seek|hunt|appl|want|wish|hop|try|think|consider|plan|dream|aim|"
    r"interested|aspir|prospective|candidate|goal|intend|would like|saving)\w*",
    re.IGNORECASE,
)
_CLAUSE_END = re.compile(r"[.!?\n]")


def wish_problem(content: str, evidence: str) -> str | None:
    """None unless the memory states as fact what the evidence only says the user wants.

    "I'm looking for a new job, senior product designer roles" must not become
    "Works as a senior product designer". Held back only when the memory's own
    words come from the wanting part of the quote and nowhere else in it, so
    "I'm a nurse looking for a flat" still gives "Works as a nurse".
    """
    if not _STATED_AS_FACT.match(content) or _WORDED_AS_WISH.search(content):
        return None
    evidence = evidence.replace("’", "'")
    stated = keywords(content)
    for wish in _WANTING.finditer(evidence):
        end = _CLAUSE_END.search(evidence, wish.end())
        stop = end.start() if end else len(evidence)
        wanted = keywords(evidence[wish.end():stop])
        said_elsewhere = keywords(evidence[:wish.start()] + " " + evidence[stop:])
        if (wanted - said_elsewhere) & stated:
            return "the user said they want this, not that they have it"
    return None


def is_wish(content: str) -> bool:
    return bool(_WORDED_AS_WISH.search(content))


def detect_account_sharing(messages: Sequence[Message]) -> bool:
    return any(p.search(text) for text in user_texts(messages) for p in _ACCOUNT_SHARING)


def subject_problem(subject: str) -> str | None:
    if subject == "user":
        return None
    return f"about {'a fictional character' if subject == 'fiction' else 'someone else'}, not the user"
