"""Forgetting in chat, done immediately when the user asks.

Three kinds of request:
Only requests count: "forget ..." at the start of a sentence or after "please",
"can you" and the like, about the user ("my", "I", "what I told you"). "I forget
the name of that cafe" or "forget the formal tone" are ordinary messages.

- specific ("forget what I told you about my job search"): matching memories
  are hard-deleted at once. Matching is by keyword, then by topic; the LLM is
  asked only when several memories match and it isn't clear which one is meant.
- bare ("forget that"): the user's previous message in this conversation is
  hidden, so extraction never sees it.
- everything ("forget everything about me"): all of the user's memories go.

In every case the forget message itself is hidden from extraction too, since
it usually repeats the thing to forget. Matching messages that haven't been
extracted yet are hidden as well, in this conversation and in the user's
other ones (another device, or a chat that ended but is still being
processed), so the fact can't be learned again from them.

When the LLM isn't available, fails, or picks none of the candidates, we err
on the side of forgetting and delete every candidate. The user is always told
"OK, I've forgotten that", so deleting nothing would make that untrue.
Deleting too much is recoverable (the user can say it again); keeping
something they asked us to forget is not.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db.repository import ConversationRepository, MemoryRepository
from app.models import Memory, Message
from app.services.llm import LLMClient, LLMError, TokenUsage, generate_json
from app.services.phrasing import said_as_request
from app.services.topics import CATEGORY_TOPICS, keywords, topics_of

logger = logging.getLogger(__name__)

# "forget ...", "stop remembering ..."; not "don't forget ...", "I forgot ..." or
# "I always forget ..." (said_as_request checks what comes before).
_FORGET = re.compile(
    r"(?P<neg>\b(?:don'?t|do not|never|won'?t)\s+)?\b(?:forget|stop remembering)\b(?P<rest>[^.!?\n]*)",
    re.IGNORECASE,
)
# "delete/erase/remove ..." only when it's clearly about memory, not "delete a file".
_DELETE = re.compile(r"\b(?:delete|erase|remove)\b(?P<rest>[^.!?\n]*)", re.IGNORECASE)
_DELETE_ABOUT_ME = re.compile(
    r"^\s*(?:what i (?:said|told you)|that|this|it|everything)\b|\bmemory\b", re.IGNORECASE
)
# "I don't want that stored": refers to the previous message.
_DONT_STORE = re.compile(
    r"\b(?:don'?t|do not) (?:want|need) (?:that|this|it) (?:stored|saved|remembered|kept)\b",
    re.IGNORECASE,
)
_EVERYTHING = re.compile(
    r"^\s*(?:everything|all of (?:it|that)|all)(?: (?:about me|you know(?: about me)?|i (?:told|said to) you))?\s*$",
    re.IGNORECASE,
)
# Lead-in words before the actual subject: "what I told you about", "that", "about" ...
_LEAD_IN = re.compile(
    r"^\s*(?:about\s+)?"
    r"(?:(?:what|everything|anything|all)\s+(?:that\s+)?i\s+(?:told|said to|said|mentioned to|shared with)"
    r"(?:\s+you)?(?:\s+about)?\s+)?"
    r"(?:the fact\s+)?(?:that\s+)?",
    re.IGNORECASE,
)
# Stop the subject at a clause break: "..., I'm staying at my current company".
_CLAUSE_BREAK = re.compile(r"[,;:]|\s(?:because|since|as|but)\s", re.IGNORECASE)
# A specific request must be about the user: "my job search", "that I moved",
# "what I told you about ...". "Forget the formal tone" is an instruction.
_ABOUT_THE_USER = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine|myself)\b", re.IGNORECASE)


@dataclass
class ForgetRequest:
    kind: Literal["specific", "bare", "everything"]
    target: str = ""


def detect_forget(text: str) -> ForgetRequest | None:
    for match in _FORGET.finditer(text):
        if match["neg"] or not said_as_request(text, match.start()):
            continue  # "don't forget to ...", "I always forget ..."
        if request := _classify(match["rest"]):
            return request
    for match in _DELETE.finditer(text):
        rest = match["rest"]
        if _DELETE_ABOUT_ME.search(rest) and said_as_request(text, match.start()):
            rest = re.sub(r"\bfrom (?:your )?memory\b", "", rest, flags=re.IGNORECASE)
            if request := _classify(rest):
                return request
    if _DONT_STORE.search(text):
        return ForgetRequest("bare")
    return None


def _classify(rest: str) -> ForgetRequest | None:
    if _EVERYTHING.match(rest):
        return ForgetRequest("everything")
    head = _CLAUSE_BREAK.split(rest, maxsplit=1)[0]
    target = _CLAUSE_BREAK.split(_LEAD_IN.sub("", rest, count=1), maxsplit=1)[0].strip()
    if not keywords(target):  # "forget that", "forget it", "forget this"
        return ForgetRequest("bare")
    if not _ABOUT_THE_USER.search(head.replace("’", "'")):
        return None  # "forget the formal tone": not about anything we remember
    return ForgetRequest("specific", target)


# --- matching memories ------------------------------------------------------------


def candidates(target: str, memories: Sequence[Memory]) -> tuple[list[Memory], bool]:
    """Memories the target may refer to, and whether the choice is ambiguous."""
    words = keywords(target)
    scored = [(len(words & keywords(m.content)), m) for m in memories]
    best = max((score for score, _ in scored), default=0)
    if best > 0:
        top = [m for score, m in scored if score == best]
        return top, len(top) > 1
    wanted = topics_of(target)
    if not wanted:
        return [], False
    topical = [m for m in memories if wanted & (set(m.topics) | {CATEGORY_TOPICS.get(m.category)})]
    return topical, len(topical) > 1


class _Choice(BaseModel):
    memory_ids: list[int]


CHOOSE_SYSTEM_PROMPT = """\
The user asked a chat assistant to forget something. You get their request and
a list of remembered facts about them. Return JSON {"memory_ids": [...]}.

Pick the ONE fact that is the closest match to what they asked to forget.
Return more than one only if the request clearly covers several facts
(e.g. "forget everything about my job", "forget both"). A fact that merely
mentions the same place, person or word is not enough.
Use only ids from the list. Return {"memory_ids": []} if none match."""


def choose_with_llm(
    llm: LLMClient, request: str, options: Sequence[Memory]
) -> tuple[list[Memory], TokenUsage]:
    listing = "\n".join(f"{m.id}: {m.content}" for m in options)
    result = generate_json(
        llm, CHOOSE_SYSTEM_PROMPT, f"Request: {request}\n\nFacts:\n{listing}\n",
        parse=_Choice.model_validate_json,
    )
    chosen = set(result.value.memory_ids)
    # Never anything outside the candidates.
    return [m for m in options if m.id in chosen], result.usage


# --- doing it -----------------------------------------------------------------------


@dataclass
class ForgetResult:
    request: ForgetRequest
    deleted: list[tuple[int, str]] = field(default_factory=list)  # (memory id, content)
    redacted_message_ids: list[int] = field(default_factory=list)
    used_llm: bool = False
    llm_chose_none: bool = False  # it did, so every candidate was deleted
    llm_error: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)


def forget(
    session: Session,
    user_id: str,
    message: Message,
    request: ForgetRequest,
    llm: LLMClient | None,
    now,
) -> ForgetResult:
    """Apply a forget request. Flushes; the caller commits."""
    conversations, memories = ConversationRepository(session), MemoryRepository(session)
    result = ForgetResult(request)
    # The user's messages not extracted yet, in every conversation of theirs.
    pending = [m for m in conversations.unextracted_user_messages(user_id) if m.id != message.id]
    earlier_here = [
        m for m in pending if m.conversation_id == message.conversation_id and m.id < message.id
    ]

    to_hide: list[Message] = [message]
    to_delete: list[Memory] = []
    if request.kind == "bare":
        to_hide += earlier_here[-1:]  # "that" can only mean the message just before
    elif request.kind == "everything":
        to_hide += pending
        to_delete = memories.list_for_user(user_id)
    else:
        words = keywords(request.target)
        to_hide += [m for m in pending if words & keywords(m.content)]
        found, ambiguous = candidates(request.target, memories.list_for_user(user_id, now=now))
        to_delete = found
        if ambiguous and llm is not None:
            try:
                chosen, result.usage = choose_with_llm(llm, message.content, found)
                result.used_llm = True
                if chosen:
                    to_delete = chosen
                else:
                    # None of them, by its reading. But the user asked to forget
                    # something and is told it's gone: delete every candidate.
                    result.llm_chose_none = True
            except LLMError as exc:
                result.llm_error = str(exc)  # keep every candidate: err on forgetting

    for hidden in to_hide:
        conversations.mark_redacted(hidden)
        result.redacted_message_ids.append(hidden.id)
    for memory in to_delete:
        result.deleted.append((memory.id, memory.content))
        memories.delete(user_id, memory.id)
    logger.info(
        "forget (%s) for %s: deleted %s, hid messages %s, llm=%s%s",
        request.kind, user_id, [i for i, _ in result.deleted], result.redacted_message_ids,
        result.used_llm, f", llm error: {result.llm_error}" if result.llm_error else "",
    )
    return result
