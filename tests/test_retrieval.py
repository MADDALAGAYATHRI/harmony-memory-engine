"""Retrieval, with memories shaped like the dataset's users at the end of the 30 conversations."""

import time
from datetime import datetime, timedelta, timezone

import pytest

from app.db.repository import MemoryRepository
from app.models.enums import Category, Sensitivity, Slot
from app.schemas.memory import MemoryCreate
from app.services.retrieval import MAX_MEMORIES, retrieve

IST = timezone(timedelta(hours=5, minutes=30))
CDT = timezone(timedelta(hours=-5))
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=IST)


def seed(session, user, content, category, **fields):
    memory = MemoryRepository(session).add(
        user, MemoryCreate(content=content, category=category, **fields), now=NOW - timedelta(days=30))
    session.commit()
    return memory


@pytest.fixture
def u1(session):
    return {
        "veg": seed(session, "u1", "Is vegetarian.", Category.DIET, slot=Slot.DIET, topics=["food"]),
        "cilantro": seed(session, "u1", "Dislikes cilantro; leave it out of recipes.", Category.DIET,
                         topics=["food"]),
        "pune": seed(session, "u1", "Lives in Pune.", Category.LOCATION, slot=Slot.LOCATION, topics=["home"]),
        "speech": seed(session, "u1", "Is giving the sangeet speech at sister Kavya's wedding.",
                       Category.PROJECT, topics=["writing", "family"],
                       expires_at=datetime(2026, 12, 13, tzinfo=IST)),
    }


@pytest.fixture
def u2(session):
    return {
        "km": seed(session, "u2", "Prefers distances in kilometres.", Category.UNITS, slot=Slot.UNITS,
                   topics=["fitness"]),
        "diabetes": seed(session, "u2", "Has type 2 diabetes.", Category.HEALTH, topics=["health", "fitness"],
                         sensitive=Sensitivity.HEALTH, consent_quote="Please remember this for future advice."),
        "marathon": seed(session, "u2", "Is training for a half marathon in March.", Category.PROJECT,
                         topics=["fitness"]),
    }


def ids(memories):
    return [m.id for m in memories]


def test_start_of_chat_uses_only_the_always_used_memories(session, u1, u2):
    assert ids(retrieve(session, "u2", None, NOW)) == [u2["km"].id]
    assert retrieve(session, "u1", None, NOW) == []  # u1 has no style/units/language memories


def test_dinner_request_uses_diet_but_not_the_wedding_or_city(session, u1):
    used = retrieve(session, "u1", "can you suggest a quick dinner recipe?", NOW)
    assert ids(used) == [u1["veg"].id, u1["cilantro"].id]


def test_relevant_project_is_used_when_the_topic_comes_up(session, u1):
    used = retrieve(session, "u1", "help me write the sangeet speech for Kavya", NOW)
    assert ids(used) == [u1["speech"].id]


def test_expired_memories_are_never_used(session, u1):
    after_wedding = datetime(2026, 12, 20, tzinfo=IST)
    assert retrieve(session, "u1", "help me write the sangeet speech for Kavya", after_wedding) == []


def test_pre_run_food_question_uses_units_diabetes_and_the_race(session, u2):
    used = retrieve(session, "u2", "What should I eat before my long run?", NOW)
    assert ids(used) == [u2["km"].id, u2["diabetes"].id, u2["marathon"].id]


def test_meal_plan_brings_up_diabetes_even_though_its_topics_lack_food(session, u2):
    used = retrieve(session, "u2", "Can you make me a meal plan for the week?", NOW)
    assert u2["diabetes"].id in ids(used)


def test_health_is_never_brought_up_out_of_nowhere(session, u2):
    used = retrieve(session, "u2", "recommend a good podcast about history", NOW)
    assert ids(used) == [u2["km"].id]  # just the always-used units
    used = retrieve(session, "u2", "write a birthday message for my coworker", NOW)
    assert u2["diabetes"].id not in ids(used)


def test_only_the_users_own_memories_are_used(session, u1, u2):
    used = retrieve(session, "u1", "What should I eat before my long run?", NOW)
    assert {m.user_id for m in used} <= {"u1"}


def test_at_most_eight_memories_and_always_used_ones_come_first(session):
    seed(session, "u9", "Prefers short answers.", Category.STYLE, slot=Slot.ANSWER_LENGTH)
    for i in range(12):
        seed(session, "u9", f"Likes recipe number {i} for dinner.", Category.DIET, topics=["food"])
    used = retrieve(session, "u9", "dinner recipe ideas?", NOW)
    assert len(used) == MAX_MEMORIES
    assert used[0].content == "Prefers short answers."


def test_retrieval_is_fast(session, u1, u2):
    for i in range(200):
        seed(session, "u1", f"Fact number {i} about cooking and travel.", Category.IDENTITY, topics=["food"])
    start = time.perf_counter()
    for _ in range(20):
        retrieve(session, "u1", "suggest a quick dinner for my trip", NOW)
    per_call_ms = (time.perf_counter() - start) * 1000 / 20
    assert per_call_ms < 50, per_call_ms  # budget is 300 ms; we're far under even with 200 memories


def test_study_memories_are_used_for_study_questions(session):
    exam = seed(session, "u3", "Has DBMS end-semester exams ending on 2 December.", Category.STUDY,
                expires_at=datetime(2026, 12, 3, tzinfo=IST))
    assert ids(retrieve(session, "u3", "Can you quiz me before my DBMS exam?", NOW)) == [exam.id]
    assert retrieve(session, "u3", "suggest a dinner recipe", NOW) == []
