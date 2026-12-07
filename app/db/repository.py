"""Data access for conversations, messages and memories.

Repositories only read and write rows: business rules live in services.
They flush but never commit; the caller owns the transaction, so a service
can apply several changes atomically.

Nothing here reads the clock: every timestamp is passed in as `now`, so
replaying the dataset gives the same result on any day.
"""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import delete, or_, select, update
from sqlalchemy.orm import Session

from app.models import Conversation, Memory, Message
from app.models.enums import ConversationStatus, Role
from app.schemas.memory import MemoryCreate, MemoryUpdate


class ConversationRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(
        self, user_id: str, started_at: datetime, conversation_id: str | None = None
    ) -> Conversation:
        conversation = Conversation(
            id=conversation_id or uuid4().hex,
            user_id=user_id,
            started_at=started_at,
            utc_offset_minutes=int(offset.total_seconds() // 60)
            if (offset := started_at.utcoffset()) is not None
            else 0,
            status=ConversationStatus.OPEN,
        )
        self.session.add(conversation)
        self.session.flush()
        return conversation

    def get(self, conversation_id: str) -> Conversation | None:
        return self.session.get(Conversation, conversation_id)

    def add_message(
        self, conversation_id: str, role: Role, content: str, now: datetime
    ) -> Message:
        message = Message(
            conversation_id=conversation_id, role=role, content=content, created_at=now
        )
        self.session.add(message)
        self.session.flush()
        return message

    def list_messages(self, conversation_id: str) -> list[Message]:
        """Read from the database every time (populate_existing), so a message
        another session hid since it was first loaded shows up as hidden."""
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.id)
            .execution_options(populate_existing=True)
        )
        return list(self.session.scalars(stmt))

    def mark_redacted(self, message: Message) -> None:
        message.redacted = True
        self.session.flush()

    def set_status(
        self,
        conversation: Conversation,
        status: ConversationStatus,
        ended_at: datetime | None = None,
        opt_out: bool | None = None,
    ) -> None:
        conversation.status = status
        if ended_at is not None:
            conversation.ended_at = ended_at
        if opt_out is not None:
            conversation.opt_out = opt_out
        self.session.flush()

    def claim_for_extraction(self, conversation_id: str) -> bool:
        """Atomically mark the conversation as being processed.

        A single UPDATE ... WHERE status IN (open, ended), so if two runs race,
        exactly one gets True. Committed at once so other sessions see it.
        """
        result = self.session.execute(
            update(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.status.in_([ConversationStatus.OPEN, ConversationStatus.ENDED]),
            )
            .values(status=ConversationStatus.PROCESSING)
        )
        self.session.commit()
        return result.rowcount == 1

    def unextracted_user_messages(self, user_id: str) -> list[Message]:
        """The user's visible messages in all their conversations not yet extracted."""
        stmt = (
            select(Message)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Conversation.user_id == user_id,
                Conversation.status.in_(
                    [ConversationStatus.OPEN, ConversationStatus.ENDED, ConversationStatus.PROCESSING]
                ),
                Message.role == Role.USER,
                Message.redacted.is_(False),
            )
            .order_by(Message.id)
        )
        return list(self.session.scalars(stmt))

    def release_stale_claims(self) -> int:
        """Put conversations left in `processing` back to `ended`.

        Called when the server starts: a run that was in progress when the
        process stopped can't still be running, and its claim would otherwise
        block that conversation forever. Committed at once.
        """
        result = self.session.execute(
            update(Conversation)
            .where(Conversation.status == ConversationStatus.PROCESSING)
            .values(status=ConversationStatus.ENDED)
        )
        self.session.commit()
        return result.rowcount

    def delete_messages(self, conversation_id: str) -> int:
        result = self.session.execute(
            delete(Message).where(Message.conversation_id == conversation_id)
        )
        self.session.flush()
        return result.rowcount


class MemoryRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def list_for_user(self, user_id: str, now: datetime | None = None) -> list[Memory]:
        """All of a user's memories; with `now`, only those not yet expired."""
        stmt = select(Memory).where(Memory.user_id == user_id)
        if now is not None:
            stmt = stmt.where(or_(Memory.expires_at.is_(None), Memory.expires_at > now))
        return list(self.session.scalars(stmt.order_by(Memory.id)))

    def get(self, user_id: str, memory_id: int) -> Memory | None:
        """Scoped by user, so one user can never read another's memory by id."""
        stmt = select(Memory).where(Memory.id == memory_id, Memory.user_id == user_id)
        return self.session.scalars(stmt).first()

    def get_by_slot(self, user_id: str, slot: str) -> Memory | None:
        stmt = select(Memory).where(Memory.user_id == user_id, Memory.slot == slot)
        return self.session.scalars(stmt).first()

    def add(self, user_id: str, data: MemoryCreate, now: datetime) -> Memory:
        memory = Memory(
            user_id=user_id,
            category=data.category,
            slot=data.slot,
            content=data.content,
            topics=[str(t) for t in data.topics],
            sensitive=data.sensitive,
            consent_quote=data.consent_quote,
            source_conversation_id=data.source_conversation_id,
            created_at=now,
            updated_at=now,
            expires_at=data.expires_at,
        )
        self.session.add(memory)
        self.session.flush()  # raises IntegrityError if the slot is taken
        return memory

    def update(self, memory: Memory, data: MemoryUpdate, now: datetime) -> Memory:
        if data.content is not None:
            memory.content = data.content
        if data.category is not None:
            memory.category = data.category
        if data.sensitive is not None:
            memory.sensitive = data.sensitive
        if data.topics is not None:
            memory.topics = [str(t) for t in data.topics]
        if data.expires_at is not None:
            memory.expires_at = data.expires_at
        if data.consent_quote is not None:
            memory.consent_quote = data.consent_quote
        memory.updated_at = now
        self.session.flush()
        return memory

    def delete(self, user_id: str, memory_id: int) -> bool:
        """Hard delete. Returns False if the memory doesn't exist for this user."""
        result = self.session.execute(
            delete(Memory).where(Memory.id == memory_id, Memory.user_id == user_id)
        )
        self.session.flush()
        return result.rowcount > 0

    def delete_all(self, user_id: str) -> int:
        result = self.session.execute(delete(Memory).where(Memory.user_id == user_id))
        self.session.flush()
        return result.rowcount
