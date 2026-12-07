from datetime import datetime, timedelta, timezone

from sqlalchemy import Boolean, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base
from app.models.enums import ConversationStatus
from app.models.types import UTCDateTime


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime)
    # The user's UTC offset when the conversation started. SQLite keeps only
    # UTC, and "end of 12 Dec" for expiry must mean the user's 12 Dec.
    utc_offset_minutes: Mapped[int] = mapped_column(Integer, default=0)
    ended_at: Mapped[datetime | None] = mapped_column(UTCDateTime, default=None)
    status: Mapped[str] = mapped_column(String(16), default=ConversationStatus.OPEN)
    opt_out: Mapped[bool] = mapped_column(Boolean, default=False)
    # Which LLM handled extraction, so a fallback model's output can be told apart.
    extraction_model: Mapped[str | None] = mapped_column(String(64), default=None)

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        order_by="Message.id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    @property
    def local_started_at(self) -> datetime:
        """started_at in the user's own timezone."""
        return self.started_at.astimezone(timezone(timedelta(minutes=self.utc_offset_minutes)))


class Message(Base):
    """Held only until extraction runs, then deleted."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    # Set by a bare "forget that": extraction never sees a redacted message.
    redacted: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
