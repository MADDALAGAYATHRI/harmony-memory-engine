"""Request and response bodies for the HTTP API."""

from typing import Literal

from pydantic import BaseModel

from app.schemas.conversation import ConversationOut
from app.schemas.memory import MemoryOut


class ConversationStarted(BaseModel):
    conversation: ConversationOut
    memories_used: list[MemoryOut]  # the always-used memories, for the system prompt


class ForgottenMemory(BaseModel):
    id: int
    content: str


class MessageHandled(BaseModel):
    message_id: int
    intent: Literal["forget", "recall"] | None
    # Set when the memory layer answers by itself ("OK, I've forgotten that.",
    # or the list of what's remembered); otherwise the assistant replies as usual.
    reply: str | None
    memories_used: list[MemoryOut]  # what to give the assistant for its reply
    forgotten: list[ForgottenMemory]  # deleted by this message, already gone


class ConversationEnded(BaseModel):
    conversation_id: str
    status: Literal["ended"]
    detail: str = "Extraction runs in the background."


class MemoriesDeleted(BaseModel):
    deleted: int
