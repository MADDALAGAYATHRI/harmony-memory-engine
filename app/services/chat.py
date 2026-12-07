"""Handling a user's message as it arrives, before any reply is generated.

Memory commands are acted on at once, not at the end of the conversation:
- a forget request deletes / hides immediately (see forget.py);
- "what do you remember about me?" is answered from the database, never by
  the model, so it shows exactly what is stored.
Everything else is just stored for extraction when the conversation ends.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from sqlalchemy.orm import Session

from app.db.repository import ConversationRepository, MemoryRepository
from app.models import Memory
from app.models.enums import ConversationStatus, Role, Sensitivity
from app.services.forget import ForgetResult, detect_forget, forget
from app.services.llm import LLMClient

FORGOT_REPLY = "OK, I've forgotten that."  # the same whether or not anything was stored

_RECALL = re.compile(
    r"\bwhat (?:do|did|else do) you (?:remember|recall)\b"
    r"|\bwhat (?:do you know|have you (?:saved|stored|remembered|got)|did you (?:save|store)) about me\b"
    r"|\b(?:show|list) (?:me )?(?:my |your |the )?memor(?:y|ies)\b",
    re.IGNORECASE,
)


@dataclass
class MessageResult:
    message_id: int
    intent: Literal["forget", "recall"] | None
    reply: str | None  # set when the memory layer answers directly
    forget: ForgetResult | None = None


def is_recall(text: str) -> bool:
    return bool(_RECALL.search(text))


def describe_memories(memories: Sequence[Memory]) -> str:
    if not memories:
        return "I don't have anything saved about you yet."
    lines = []
    for m in memories:
        note = " (health: saved because you asked me to)" if m.sensitive == Sensitivity.HEALTH else ""
        lines.append(f"- {m.content}{note}")
    return "Here's what I remember about you:\n" + "\n".join(lines) + (
        "\nYou can ask me to forget any of it."
    )


def handle_user_message(
    session: Session,
    conversation_id: str,
    content: str,
    now: datetime,
    llm: LLMClient | None = None,
) -> MessageResult:
    conversations = ConversationRepository(session)
    conversation = conversations.get(conversation_id)
    if conversation is None:
        raise ValueError(f"unknown conversation {conversation_id!r}")
    if conversation.status != ConversationStatus.OPEN:
        raise ValueError(f"conversation {conversation_id!r} has ended")

    message = conversations.add_message(conversation_id, Role.USER, content, now=now)
    result = MessageResult(message.id, intent=None, reply=None)

    if (request := detect_forget(content)) is not None:
        result.intent, result.reply = "forget", FORGOT_REPLY
        result.forget = forget(session, conversation.user_id, message, request, llm, now)
    elif is_recall(content):
        memories = MemoryRepository(session).list_for_user(conversation.user_id, now=now)
        result.intent, result.reply = "recall", describe_memories(memories)

    session.commit()  # deletions are visible everywhere from this moment
    return result
