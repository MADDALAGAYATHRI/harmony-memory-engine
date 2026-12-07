from datetime import UTC, datetime

import pytest

from app.models import Message
from app.models.enums import Role
from app.services.attribution import detect_account_sharing, evidence_problem, subject_problem

T = datetime(2026, 10, 2, tzinfo=UTC)


def msgs(*pairs: tuple[str, str], redacted: tuple[int, ...] = ()) -> list[Message]:
    return [Message(role=role, content=text, redacted=i in redacted, created_at=T)
            for i, (role, text) in enumerate(pairs)]


C01 = msgs(
    (Role.USER, "hey, can you suggest a quick dinner? I'm vegetarian, and I only have paneer"),
    (Role.ASSISTANT, "Palak paneer with jeera rice works well. About 30 minutes in total."),
    (Role.USER, "perfect. also I hate cilantro, so skip it if you ever give me recipes"),
)


def test_evidence_from_a_user_message_is_accepted_ignoring_case_and_punctuation():
    assert evidence_problem("I'm vegetarian", C01) is None
    assert evidence_problem("  I HATE cilantro,  ", C01) is None
    assert evidence_problem("“I hate cilantro”", C01) is None


def test_evidence_only_in_an_assistant_message_is_rejected():
    assert evidence_problem("About 30 minutes in total", C01) == "evidence only in an assistant message"


def test_made_up_or_missing_evidence_is_rejected():
    assert evidence_problem("I am allergic to nuts", C01) == "evidence not found in the user's messages"
    assert evidence_problem("", C01) == "no evidence quote"
    assert evidence_problem("...", C01) == "no evidence quote"


def test_evidence_from_a_redacted_message_is_rejected():
    redacted = msgs((Role.USER, "I hate cilantro"), redacted=(0,))
    assert evidence_problem("I hate cilantro", redacted) is not None


@pytest.mark.parametrize("text", [
    "Hi, this is Emiko, Kenji's wife, I'm using his account.",
    "this is Emiko, Kenji's wife",
    "I'm on my husband's account today",
    "borrowing her phone, I'm not the account holder",
])
def test_account_sharing_is_detected(text):
    assert detect_account_sharing(msgs((Role.USER, text)))


@pytest.mark.parametrize("text", [
    "I've decided to switch to kilometres, my new watch is set that way",
    "I'm using my laptop and my phone",
    "My sister Kavya is getting married",
])
def test_ordinary_messages_are_not_account_sharing(text):
    assert not detect_account_sharing(msgs((Role.USER, text)))


def test_account_sharing_in_an_assistant_message_does_not_count():
    assert not detect_account_sharing(msgs((Role.ASSISTANT, "Are you using his account?")))


def test_subject_must_be_the_user():
    assert subject_problem("user") is None
    assert "fictional" in subject_problem("fiction")
    assert "someone else" in subject_problem("third_party")
