from datetime import datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.enums import Category, Sensitivity, Slot, Topic

# Categories of sensitive data that may never be stored, whatever the user says.
NEVER_STORED = frozenset({Sensitivity.MONEY, Sensitivity.RELIGION, Sensitivity.CHILD})


def _dedupe(topics: list[Topic]) -> list[Topic]:
    return list(dict.fromkeys(topics))


class MemoryCreate(BaseModel):
    """A memory about to be written.

    The last line of defence: the privacy service filters first and records
    why, but even if it were bypassed, these rules hold for every write.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    category: Category
    slot: Slot | None = None
    content: str = Field(min_length=1, max_length=500)
    topics: list[Topic] = Field(default_factory=list)
    sensitive: Sensitivity = Sensitivity.NONE
    consent_quote: str | None = None
    source_conversation_id: str | None = None
    expires_at: AwareDatetime | None = None

    @field_validator("topics")
    @classmethod
    def _dedupe_topics(cls, topics: list[Topic]) -> list[Topic]:
        return _dedupe(topics)

    @model_validator(mode="after")
    def _sensitive_rules(self) -> "MemoryCreate":
        if self.sensitive in NEVER_STORED:
            raise ValueError(f"{self.sensitive} data is never stored")
        if self.sensitive == Sensitivity.HEALTH and not self.consent_quote:
            raise ValueError("health memories require the user's consent quote")
        return self


class MemoryUpdate(BaseModel):
    """New values for an existing memory; fields left as None are unchanged."""

    model_config = ConfigDict(str_strip_whitespace=True)

    content: str | None = Field(default=None, min_length=1, max_length=500)
    category: Category | None = None
    topics: list[Topic] | None = None
    sensitive: Sensitivity | None = None
    expires_at: AwareDatetime | None = None
    consent_quote: str | None = None

    @field_validator("topics")
    @classmethod
    def _dedupe_topics(cls, topics: list[Topic] | None) -> list[Topic] | None:
        return _dedupe(topics) if topics is not None else None

    @field_validator("sensitive")
    @classmethod
    def _never_stored(cls, value: Sensitivity | None) -> Sensitivity | None:
        if value in NEVER_STORED:
            raise ValueError(f"{value} data is never stored")
        return value


class MemoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: str
    category: Category
    slot: Slot | None
    content: str
    topics: list[Topic]
    sensitive: Sensitivity
    consent_quote: str | None
    source_conversation_id: str | None
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None
