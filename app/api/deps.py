"""Shared route dependencies. Tests swap the LLM and the clock through create_app()."""

from collections.abc import Callable
from datetime import datetime

from fastapi import Depends, HTTPException, Request, status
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


def get_conversation(conversation_id: str, session: Session = Depends(get_session)) -> Conversation:
    conversation = ConversationRepository(session).get(conversation_id)
    if conversation is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Conversation {conversation_id!r} not found")
    return conversation
