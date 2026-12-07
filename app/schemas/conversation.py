from datetime import datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.models.enums import ConversationStatus, Role


class ConversationCreate(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    # Optional so replay can keep the dataset's ids (c01, ...) and timestamps.
    conversation_id: str | None = Field(default=None, min_length=1, max_length=64)
    started_at: AwareDatetime | None = None


class MessageCreate(BaseModel):
    role: Role
    content: str = Field(min_length=1, max_length=20_000)


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: Role
    content: str
    redacted: bool
    created_at: datetime


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    started_at: datetime
    ended_at: datetime | None
    status: ConversationStatus
    opt_out: bool
    extraction_model: str | None
