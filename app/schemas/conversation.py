from datetime import datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.models.enums import ConversationStatus, Role


class ConversationCreate(BaseModel):
    # Unknown fields are refused: in particular a caller can't pick the
    # conversation id. The server makes a random one, which nobody can guess.
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=64)
    started_at: AwareDatetime | None = None  # defaults to now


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
