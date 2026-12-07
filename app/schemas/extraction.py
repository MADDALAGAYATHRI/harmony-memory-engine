"""The JSON the extraction LLM must return.

Parsing is in two levels so one bad operation can't sink the rest:
- `ExtractionOutput` is the top-level shape. If it doesn't parse, the JSON is
  "broken" and the call is retried once.
- Each item in `operations` is validated separately as an `ExtractedOp`; an
  invalid one is blocked with a reason, the others still apply.
"""

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.enums import Category, Sensitivity, Slot, Topic


class ExtractedOp(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    op: Literal["add", "update", "delete"]
    memory_id: int | None = None  # required for update and delete
    category: Category | None = None
    slot: Slot | None = None
    content: str | None = None
    topics: list[Topic] = Field(default_factory=list)
    subject: Literal["user", "third_party", "fiction"] = "user"
    sensitive: Sensitivity = Sensitivity.NONE
    evidence: str = ""  # exact quote from a user message
    consent_quote: str | None = None
    expires_on: date | None = None  # last day the memory is relevant
    reason: str = ""  # the model's short justification, for logs only

    # Be lenient with optional labels: an unknown topic or slot is dropped
    # rather than throwing away an otherwise valid operation.
    @field_validator("topics", mode="before")
    @classmethod
    def _known_topics(cls, value: Any) -> Any:
        if isinstance(value, list):
            known = {t.value for t in Topic}
            return [v for v in value if v in known]
        return value

    @field_validator("slot", mode="before")
    @classmethod
    def _known_slot(cls, value: Any) -> Any:
        return value if value in {s.value for s in Slot} else None


class ExtractionOutput(BaseModel):
    """Top-level shape. Operations stay raw dicts until validated one by one."""

    account_holder_speaking: bool = True
    operations: list[dict[str, Any]] = Field(default_factory=list)
