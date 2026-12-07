from datetime import datetime

from sqlalchemy import JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base
from app.models.enums import Sensitivity
from app.models.types import UTCDateTime


class Memory(Base):
    __tablename__ = "memories"
    # One value per (user, slot). SQLite treats NULLs as distinct, so memories
    # without a slot are unaffected.
    __table_args__ = (UniqueConstraint("user_id", "slot", name="uq_memories_user_slot"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    category: Mapped[str] = mapped_column(String(32))
    slot: Mapped[str | None] = mapped_column(String(32), default=None)
    content: Mapped[str] = mapped_column(Text)
    topics: Mapped[list[str]] = mapped_column(JSON, default=list)
    sensitive: Mapped[str] = mapped_column(String(16), default=Sensitivity.NONE)
    # The user's own words giving consent, required for sensitive=health.
    consent_quote: Mapped[str | None] = mapped_column(Text, default=None)
    # Plain id, not a foreign key: a memory outlives its conversation's messages.
    source_conversation_id: Mapped[str | None] = mapped_column(String(64), default=None)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime)
    expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime, default=None)
