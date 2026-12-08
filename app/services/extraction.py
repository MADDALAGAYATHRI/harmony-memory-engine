"""Learn memories from a finished conversation.

Runs after the conversation ends, never while the user waits for a reply:

1. Opt-out check in code: if the user asked not to save the chat, skip it
   without calling the LLM.
2. One LLM call: policy prompt + existing memories + transcript -> operations.
3. Every operation passes attribution and privacy checks in plain Python,
   against the messages as they are after the call (a forget may have hidden
   some meanwhile).
4. Surviving operations are applied in one transaction; an "add" for a
   single-value slot that is already filled becomes an update.
5. The transcript is deleted, so nothing forgotten can survive in it.

Two times are kept apart:
- the conversation's own date (its start, in the user's timezone): dates in
  the chat ("on 12 Dec") are read against it, so a replay gives the same
  memories on any day;
- `now`, when this run writes its changes: memories' created/updated times.
  The live server passes the real time; replay passes started_at. It defaults
  to the conversation's start, never the real clock.
`ended_at` is set by /end and kept; a run only fills it in if it's missing.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Any, Literal

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.db.repository import ConversationRepository, MemoryRepository
from app.models import Memory, Message
from app.models.enums import ConversationStatus, Sensitivity, Slot
from app.schemas.extraction import ExtractedOp, ExtractionOutput
from app.schemas.memory import MemoryCreate, MemoryUpdate
from app.services import attribution, privacy
from app.services.attribution import normalise
from app.services.llm import LLMClient, LLMError, TokenUsage, generate_json
from app.services.prompts import EXTRACTION_SYSTEM_PROMPT, build_extraction_prompt

# "please don't save anything from this chat", "don't remember any of this", "off the record"
_OPT_OUT = re.compile(
    r"\b(don'?t|do not|never)\s+(save|store|remember|keep|record|log)\s+"
    r"(anything|any of (this|it)|this (chat|conversation)|(from )?this chat)\b"
    r"|\boff the record\b",
    re.IGNORECASE,
)


@dataclass
class OpOutcome:
    raw: dict[str, Any]
    status: Literal["applied", "blocked"]
    action: Literal["add", "update", "delete"] | None = None
    memory_id: int | None = None
    content: str | None = None
    reason: str | None = None  # why it was blocked, or a note (e.g. add -> update)


@dataclass
class ExtractionReport:
    conversation_id: str
    user_id: str
    status: Literal["processed", "skipped", "failed", "already_done", "busy"]
    detail: str | None = None
    model: str | None = None  # the LLM that answered (None if no call was made)
    raw_outputs: list[str] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    outcomes: list[OpOutcome] = field(default_factory=list)

    @property
    def applied(self) -> list[OpOutcome]:
        return [o for o in self.outcomes if o.status == "applied"]

    @property
    def blocked(self) -> list[OpOutcome]:
        return [o for o in self.outcomes if o.status == "blocked"]


def detect_opt_out(messages: Sequence[Message]) -> bool:
    return any(_OPT_OUT.search(text) for text in attribution.user_texts(messages))


def process_conversation(
    session: Session, conversation_id: str, llm: LLMClient, now: datetime | None = None
) -> ExtractionReport:
    conversations = ConversationRepository(session)
    conversation = conversations.get(conversation_id)
    if conversation is None:
        raise ValueError(f"unknown conversation {conversation_id!r}")
    report = ExtractionReport(conversation_id, conversation.user_id, status="processed")
    if conversation.status in (ConversationStatus.PROCESSED, ConversationStatus.SKIPPED):
        report.status = "already_done"
        return report
    # Only one run per conversation: a second one (a retry racing the
    # background task) stops here instead of storing everything twice.
    if not conversations.claim_for_extraction(conversation_id):
        report.status = "busy"
        return report

    as_of = conversation.local_started_at  # what dates said in the chat are read against
    now = now or as_of  # when the changes are written
    ended_at = conversation.ended_at or now  # /end's real time wins; replay has none
    messages = conversations.list_messages(conversation_id)

    # 1. Opt-out: no LLM call, nothing stored, transcript deleted.
    if detect_opt_out(messages):
        conversations.set_status(
            conversation, ConversationStatus.SKIPPED, ended_at=ended_at, opt_out=True
        )
        conversations.delete_messages(conversation_id)
        session.commit()
        report.status, report.detail = "skipped", "user asked not to save this conversation"
        return report

    # 2. One LLM call (retried once if the JSON is broken).
    memories = MemoryRepository(session)
    existing = memories.list_for_user(conversation.user_id, now=now)
    try:
        result = generate_json(
            llm,
            EXTRACTION_SYSTEM_PROMPT,
            build_extraction_prompt(as_of, existing, messages),
            parse=ExtractionOutput.model_validate_json,
        )
    except LLMError as exc:
        # Keep the transcript so extraction can be retried later.
        conversations.set_status(conversation, ConversationStatus.ENDED, ended_at=ended_at)
        session.commit()
        report.status, report.detail = "failed", str(exc)
        return report
    report.raw_outputs, report.usage, report.model = result.raw_outputs, result.usage, result.model
    # A forget may have come in (from another chat) while the model was
    # working: re-read the messages, so evidence from a message hidden since
    # then no longer counts and the forgotten fact isn't stored.
    messages = conversations.list_messages(conversation_id)

    # 3 + 4. Check and apply every operation in one transaction.
    sharing = (not result.value.account_holder_speaking) or attribution.detect_account_sharing(
        messages
    )
    try:
        for raw in result.value.operations:
            if sharing:
                report.outcomes.append(
                    OpOutcome(raw, "blocked", reason="speaker is not the account holder")
                )
                continue
            report.outcomes.append(
                _apply(raw, conversation.user_id, conversation_id, messages, memories, as_of, now)
            )
        # 5. Done: drop the transcript.
        conversation.extraction_model = result.model
        conversations.set_status(conversation, ConversationStatus.PROCESSED, ended_at=ended_at)
        conversations.delete_messages(conversation_id)
        session.commit()
    except Exception:
        session.rollback()
        # Release the claim so the conversation can be retried.
        conversations.set_status(conversation, ConversationStatus.ENDED, ended_at=ended_at)
        session.commit()
        raise
    return report


def _apply(
    raw: dict[str, Any],
    user_id: str,
    conversation_id: str,
    messages: Sequence[Message],
    memories: MemoryRepository,
    as_of: datetime,
    now: datetime,
) -> OpOutcome:
    def blocked(reason: str, op: ExtractedOp | None = None) -> OpOutcome:
        return OpOutcome(
            raw, "blocked", action=op.op if op else None,
            content=op.content if op else None, reason=reason,
        )

    try:
        op = ExtractedOp.model_validate(raw)
    except ValidationError as exc:
        return blocked(f"invalid operation: {exc.errors()[0]['msg']}")

    if op.op == "delete":
        target = memories.get(user_id, op.memory_id) if op.memory_id is not None else None
        if target is None:
            return blocked("delete of an unknown memory id", op)
        content = target.content
        memories.delete(user_id, target.id)
        return OpOutcome(raw, "applied", "delete", target.id, content)

    # add / update
    if not op.content:
        return blocked("no content", op)
    if problem := attribution.subject_problem(op.subject):
        return blocked(problem, op)
    if problem := attribution.evidence_problem(op.evidence, messages):
        return blocked(problem, op)
    if problem := attribution.wish_problem(op.content, op.evidence):
        return blocked(problem, op)
    if op.slot == Slot.LOCATION and attribution.is_wish(op.content):
        # "Is thinking about moving to Lisbon" must not replace where they live now.
        op = op.model_copy(update={"slot": None})

    target: Memory | None = None
    note = None
    if op.op == "update" and op.memory_id is None:
        # "I moved to Pune" reads like an update even when nothing was stored
        # before. With no id there's nothing to update: treat it as an add
        # (which still becomes an update below if its slot is already filled).
        note = "update without a memory id treated as add"
    elif op.op == "update":
        target = memories.get(user_id, op.memory_id)
        if target is None:
            return blocked("update of an unknown memory id", op)
    if target is None and op.slot is not None:
        target = memories.get_by_slot(user_id, op.slot)
        if target is not None:
            note = (
                f"add converted to update: slot '{op.slot}' already set"
                if op.op == "add"
                else f"update without a memory id matched by slot '{op.slot}'"
            )

    if target is None and (dup := _duplicate(op.content, memories.list_for_user(user_id))):
        return blocked(f"duplicate of memory {dup.id}", op)

    category = op.category or (target.category if target else None)
    if category is None:
        return blocked("no category", op)

    user_texts = attribution.user_texts(messages)
    sensitivity = privacy.effective_sensitivity(op.sensitive, category, op.content)
    already_consented = bool(
        target and target.sensitive == Sensitivity.HEALTH and target.consent_quote
    )
    if already_consented and sensitivity == Sensitivity.NONE:
        sensitivity = Sensitivity.HEALTH  # an update never makes health data less sensitive
    if problem := privacy.privacy_problem(
        sensitivity, op.consent_quote, user_texts, already_consented
    ):
        return blocked(problem, op)
    new_consent = (
        op.consent_quote
        if sensitivity == Sensitivity.HEALTH and privacy.is_explicit_consent(op.consent_quote, user_texts)
        else None
    )

    expires_at = None
    if op.expires_on is not None:
        # The memory stays relevant until the end of that day, in the user's timezone.
        expires_at = datetime.combine(op.expires_on + timedelta(days=1), time(0), tzinfo=as_of.tzinfo)
        if expires_at <= now:
            return blocked("already in the past", op)

    try:
        if target is not None:
            memories.update(
                target,
                MemoryUpdate(
                    content=op.content,
                    category=category,
                    topics=op.topics or None,
                    sensitive=sensitivity,
                    expires_at=expires_at,
                    consent_quote=new_consent,
                ),
                now=now,
            )
            return OpOutcome(raw, "applied", "update", target.id, target.content, note)

        created = memories.add(
            user_id,
            MemoryCreate(
                category=category,
                slot=op.slot,
                content=op.content,
                topics=op.topics,
                sensitive=sensitivity,
                consent_quote=new_consent,
                source_conversation_id=conversation_id,
                expires_at=expires_at,
            ),
            now=now,
        )
    except ValidationError as exc:
        return blocked(f"invalid memory: {exc.errors()[0]['msg']}", op)
    return OpOutcome(raw, "applied", "add", created.id, created.content, note)


def _duplicate(content: str, existing: Sequence[Memory]) -> Memory | None:
    key = normalise(content)
    return next((m for m in existing if normalise(m.content) == key), None)
