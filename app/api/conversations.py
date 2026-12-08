"""Chat lifecycle: start, add messages, end. Routes stay thin; services do the work."""

import logging
from collections.abc import Callable
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_conversation, get_forget_llm, get_llm, get_now
from app.db.repository import ConversationRepository
from app.db.session import get_session
from app.models import Conversation
from app.models.enums import ConversationStatus, Role
from app.schemas.api import ConversationEnded, ConversationStarted, ForgottenMemory, MessageHandled
from app.schemas.conversation import ConversationCreate, ConversationOut, MessageCreate
from app.schemas.memory import MemoryOut
from app.services.chat import handle_user_message
from app.services.extraction import process_conversation
from app.services.llm import LLMClient
from app.services.retrieval import retrieve

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/conversations", tags=["conversations"])


def _require_open(conversation: Conversation) -> None:
    if conversation.status != ConversationStatus.OPEN:
        raise HTTPException(status.HTTP_409_CONFLICT, "This conversation has already ended")


@router.post("", status_code=status.HTTP_201_CREATED, response_model=ConversationStarted)
def start_conversation(
    body: ConversationCreate,
    session: Session = Depends(get_session),
    now: datetime = Depends(get_now),
) -> ConversationStarted:
    started_at = body.started_at or now
    conversation = ConversationRepository(session).create(body.user_id, started_at)
    session.commit()
    memories = retrieve(session, body.user_id, None, started_at)
    return ConversationStarted(
        conversation=ConversationOut.model_validate(conversation),
        memories_used=[MemoryOut.model_validate(m) for m in memories],
    )


@router.get("/{conversation_id}", response_model=ConversationOut)
def get_conversation_status(conversation: Conversation = Depends(get_conversation)) -> Conversation:
    """Status, and which model handled extraction once it's done."""
    return conversation


@router.post("/{conversation_id}/messages", response_model=MessageHandled)
def add_message(
    body: MessageCreate,
    conversation: Conversation = Depends(get_conversation),
    session: Session = Depends(get_session),
    llm: LLMClient | None = Depends(get_forget_llm),
    now: datetime = Depends(get_now),
) -> MessageHandled:
    _require_open(conversation)
    if body.role == Role.ASSISTANT:
        message = ConversationRepository(session).add_message(
            conversation.id, Role.ASSISTANT, body.content, now=now
        )
        session.commit()
        return MessageHandled(message_id=message.id, intent=None, reply=None,
                              memories_used=[], forgotten=[])

    result = handle_user_message(session, conversation.id, body.content, now, llm)
    # Retrieval runs after any forget, so a just-deleted memory is never used.
    used = [] if result.intent else retrieve(session, conversation.user_id, body.content, now)
    forgotten = result.forget.deleted if result.forget else []
    return MessageHandled(
        message_id=result.message_id,
        intent=result.intent,
        reply=result.reply,
        memories_used=[MemoryOut.model_validate(m) for m in used],
        forgotten=[ForgottenMemory(id=i, content=c) for i, c in forgotten],
    )


@router.post(
    "/{conversation_id}/end", status_code=status.HTTP_202_ACCEPTED, response_model=ConversationEnded
)
def end_conversation(
    request: Request,
    background: BackgroundTasks,
    conversation: Conversation = Depends(get_conversation),
    session: Session = Depends(get_session),
    llm: LLMClient | None = Depends(get_llm),
    now: datetime = Depends(get_now),
) -> ConversationEnded:
    _require_open(conversation)
    ConversationRepository(session).set_status(conversation, ConversationStatus.ENDED, ended_at=now)
    session.commit()  # no more messages from here on
    background.add_task(
        _extract, request.app.state.session_factory, conversation.id, llm, request.app.state.clock
    )
    return ConversationEnded(conversation_id=conversation.id, status="ended")


@router.post(
    "/{conversation_id}/retry", status_code=status.HTTP_202_ACCEPTED, response_model=ConversationEnded
)
def retry_extraction(
    request: Request,
    background: BackgroundTasks,
    conversation: Conversation = Depends(get_conversation),
    llm: LLMClient | None = Depends(get_llm),
) -> ConversationEnded:
    """Run extraction again for a chat whose first run failed.

    Only for a chat that is ended and not yet processed: its transcript is
    still there. If a run is already going, the claim in extraction makes
    this one step aside, so nothing is stored twice.
    """
    if conversation.status != ConversationStatus.ENDED:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Only an ended, unprocessed conversation can be retried (this one is {conversation.status})",
        )
    background.add_task(
        _extract, request.app.state.session_factory, conversation.id, llm, request.app.state.clock
    )
    return ConversationEnded(conversation_id=conversation.id, status="ended")


def _extract(
    session_factory: sessionmaker[Session],
    conversation_id: str,
    llm: LLMClient | None,
    clock: Callable[[], datetime],
) -> None:
    """Runs after the 202 is sent, with its own database session.

    Passes the real time, read when the run starts, so memories get the time
    they were actually written (the chat's own date still governs expiry).
    """
    if llm is None:
        logger.warning("No LLM configured; %s left ended for a later retry", conversation_id)
        return
    with session_factory() as session:
        try:
            report = process_conversation(session, conversation_id, llm, now=clock())
        except Exception:
            logger.exception("Extraction crashed for %s", conversation_id)
            return
    if report.status == "failed":
        logger.warning("Extraction failed for %s, kept for a retry: %s", conversation_id, report.detail)
        return
    logger.info(
        "Extraction %s: %s by %s, %d applied, %d blocked",
        conversation_id, report.status, report.model, len(report.applied), len(report.blocked),
    )
