from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError, StatementError

from app.db.repository import ConversationRepository, MemoryRepository
from app.models import Conversation, Message
from app.models.enums import Category, ConversationStatus, Role, Sensitivity, Slot, Topic
from app.schemas.memory import MemoryCreate, MemoryUpdate
from tests.conftest import NOW


def memory(content="Lives in Pune", **overrides) -> MemoryCreate:
    fields = {"category": Category.LOCATION, "content": content}
    return MemoryCreate(**(fields | overrides))


# --- tables and time handling ---------------------------------------------


def test_init_db_creates_the_three_tables(session):
    tables = set(inspect(session.get_bind()).get_table_names())
    assert tables == {"conversations", "messages", "memories"}


def test_timestamps_keep_the_same_instant_and_come_back_as_utc(session):
    repo = ConversationRepository(session)
    repo.create("u1", started_at=NOW, conversation_id="c01")  # NOW is +05:30
    session.commit()
    session.expire_all()

    stored = repo.get("c01").started_at
    assert stored.tzinfo == UTC
    assert stored == NOW  # same instant
    assert stored.hour == 3 and stored.minute == 44  # 09:14 IST is 03:44 UTC


def test_naive_datetimes_are_rejected(session):
    with pytest.raises(StatementError):
        ConversationRepository(session).create("u1", started_at=datetime(2026, 10, 2))


def test_expired_memories_are_hidden_only_when_now_is_given(session):
    repo = MemoryRepository(session)
    repo.add("u1", memory("Sister's wedding on 12 Dec", category=Category.FAMILY,
                          expires_at=NOW + timedelta(days=1)), now=NOW)
    repo.add("u1", memory("Vegetarian", category=Category.DIET), now=NOW)

    assert len(repo.list_for_user("u1")) == 2
    assert len(repo.list_for_user("u1", now=NOW)) == 2
    later = (NOW + timedelta(days=2)).astimezone(UTC)  # different offset, same idea
    assert [m.content for m in repo.list_for_user("u1", now=later)] == ["Vegetarian"]


# --- conversations and messages ----------------------------------------------


def test_messages_keep_order_and_can_be_redacted_and_deleted(session):
    repo = ConversationRepository(session)
    repo.create("u1", started_at=NOW, conversation_id="c01")
    first = repo.add_message("c01", Role.USER, "I hate cilantro", now=NOW)
    repo.add_message("c01", Role.ASSISTANT, "Noted.", now=NOW)

    repo.mark_redacted(first)
    messages = repo.list_messages("c01")
    assert [m.content for m in messages] == ["I hate cilantro", "Noted."]
    assert [m.redacted for m in messages] == [True, False]

    assert repo.delete_messages("c01") == 2
    assert repo.list_messages("c01") == []


def test_set_status_records_end_and_opt_out(session):
    repo = ConversationRepository(session)
    conversation = repo.create("u3", started_at=NOW)
    repo.set_status(conversation, ConversationStatus.SKIPPED, ended_at=NOW, opt_out=True)

    assert conversation.status == ConversationStatus.SKIPPED
    assert conversation.ended_at == NOW
    assert conversation.opt_out is True
    assert len(conversation.id) == 32  # generated id when none is given


def test_deleting_a_conversation_cascades_to_its_messages(session):
    repo = ConversationRepository(session)
    repo.create("u1", started_at=NOW, conversation_id="c01")
    repo.add_message("c01", Role.USER, "hi", now=NOW)
    session.commit()

    session.delete(session.get(Conversation, "c01"))
    session.commit()
    assert session.scalars(select(Message)).all() == []


# --- memories -----------------------------------------------------------------


def test_add_and_update_memory(session):
    repo = MemoryRepository(session)
    created = repo.add("u1", memory(slot=Slot.LOCATION, topics=[Topic.HOME, Topic.HOME],
                                    source_conversation_id="c01"), now=NOW)
    assert created.topics == ["home"]
    assert created.created_at == created.updated_at == NOW

    later = NOW + timedelta(days=30)
    repo.update(created, MemoryUpdate(content="Lives in Pune (moved Nov 2026)"), now=later)
    session.commit()
    session.expire_all()

    reloaded = repo.get("u1", created.id)
    assert reloaded.content == "Lives in Pune (moved Nov 2026)"
    assert reloaded.topics == ["home"]  # untouched
    assert reloaded.created_at == NOW and reloaded.updated_at == later


def test_slot_is_unique_per_user_but_not_across_users(session):
    repo = MemoryRepository(session)
    repo.add("u1", memory(slot=Slot.LOCATION), now=NOW)
    repo.add("u2", memory("Lives in Austin", slot=Slot.LOCATION), now=NOW)
    # Memories without a slot never clash.
    repo.add("u1", memory("Writing a novel", category=Category.PROJECT), now=NOW)
    repo.add("u1", memory("Training for a half marathon", category=Category.PROJECT), now=NOW)

    assert repo.get_by_slot("u1", Slot.LOCATION).content == "Lives in Pune"
    with pytest.raises(IntegrityError):
        repo.add("u1", memory("Lives in Bengaluru", slot=Slot.LOCATION), now=NOW)


def test_get_and_delete_are_scoped_to_the_user(session):
    repo = MemoryRepository(session)
    theirs = repo.add("u2", memory("Uses miles", category=Category.UNITS), now=NOW)

    assert repo.get("u1", theirs.id) is None
    assert repo.delete("u1", theirs.id) is False
    assert repo.get("u2", theirs.id) is not None

    assert repo.delete("u2", theirs.id) is True
    assert repo.get("u2", theirs.id) is None
    assert repo.delete("u2", theirs.id) is False


def test_delete_all_only_touches_that_user(session):
    repo = MemoryRepository(session)
    repo.add("u1", memory(), now=NOW)
    repo.add("u1", memory("Vegetarian", category=Category.DIET), now=NOW)
    repo.add("u2", memory("Uses miles", category=Category.UNITS), now=NOW)

    assert repo.delete_all("u1") == 2
    assert repo.list_for_user("u1") == []
    assert len(repo.list_for_user("u2")) == 1


# --- schema guarantees ----------------------------------------------------------


@pytest.mark.parametrize("kind", [Sensitivity.MONEY, Sensitivity.RELIGION, Sensitivity.CHILD])
def test_never_stored_categories_cannot_be_built(kind):
    with pytest.raises(ValidationError, match="never stored"):
        memory("anything", category=Category.FAMILY, sensitive=kind)


def test_health_memory_requires_consent_quote():
    with pytest.raises(ValidationError, match="consent"):
        memory("Has type 2 diabetes", category=Category.HEALTH, sensitive=Sensitivity.HEALTH)

    ok = memory("Has type 2 diabetes", category=Category.HEALTH, sensitive=Sensitivity.HEALTH,
                consent_quote="  Please remember this for future advice.  ")
    assert ok.consent_quote == "Please remember this for future advice."


@pytest.mark.parametrize("bad", [
    {"category": "hobbies"},
    {"topics": ["gardening"]},
    {"content": "   "},
    {"expires_at": datetime(2026, 12, 12)},  # naive
])
def test_invalid_memories_are_rejected(bad):
    with pytest.raises(ValidationError):
        memory(**bad)
