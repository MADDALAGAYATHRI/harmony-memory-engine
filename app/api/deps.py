"""Shared route dependencies. Tests swap the LLM and the clock through create_app()."""

from collections.abc import Callable
from datetime import datetime

from fastapi import Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from app.db.repository import ConversationRepository
from app.db.session import get_session
from app.models import Conversation
from app.services.llm import LLMClient


def get_llm(request: Request) -> LLMClient | None:
    """For extraction (background)."""
    return request.app.state.llm


def get_forget_llm(request: Request) -> LLMClient | None:
    """For choosing what to forget (while the user waits)."""
    return request.app.state.forget_llm


def get_now(request: Request) -> datetime:
    clock: Callable[[], datetime] = request.app.state.clock
    return clock()


def get_conversation(
    conversation_id: str,
    user_id: str = Query(min_length=1, max_length=64, description="The conversation's owner"),
    session: Session = Depends(get_session),
) -> Conversation:
    """The conversation, only for its own user.

    Someone else's conversation gives the same 404 as a missing one, so a
    conversation id alone is not enough to read or act on a user's memories.
    """
    conversation = ConversationRepository(session).get(conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Conversation {conversation_id!r} not found")
    return conversation
