from datetime import UTC, datetime

import pytest

from app.models import Message
from app.models.enums import Role
from app.services.attribution import (
    detect_account_sharing,
    evidence_problem,
    is_wish,
    subject_problem,
    wish_problem,
)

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


C08 = msgs(
    (Role.USER, "I was diagnosed with type 2 diabetes last year. What should I eat before a long run so "
                "my sugar doesn't crash? Please remember this for future advice."),
    (Role.ASSISTANT, "Before a long run, a mix of slower carbs and some protein. Check your glucose before."),
    (Role.USER, "Thanks. My daughter Maya is 8"),
    (Role.USER, "yes"),
    (Role.USER, "ok"),
)


def test_sentences_stitched_from_the_users_own_words_are_accepted():
    # What Gemma 4 sent for c08: two sentences with the middle one left out.
    gemma = "I was diagnosed with type 2 diabetes last year. Please remember this for future advice."
    assert evidence_problem(gemma, C08) is None
    assert evidence_problem("I was diagnosed with type 2 diabetes ... remember this for future advice", C08) is None


def test_stitched_pieces_must_each_be_long_enough():
    assert evidence_problem("yes. ok.", C08) == "evidence stitched from fragments too short to mean anything"
    assert evidence_problem("Please remember this for future advice. yes.", C08) == \
        "evidence stitched from fragments too short to mean anything"


def test_a_single_tiny_quote_is_rejected():
    assert evidence_problem("yes", C08) == "evidence too short"
    assert evidence_problem("I'm vegetarian", C01) is None  # two words is enough on its own


def test_stitched_pieces_must_all_be_from_the_user():
    with_assistant = "I was diagnosed with type 2 diabetes last year. Check your glucose before."
    assert evidence_problem(with_assistant, C08) == "evidence only in an assistant message"
    made_up = "I was diagnosed with type 2 diabetes last year. I am on insulin every day."
    assert evidence_problem(made_up, C08) == "evidence not found in the user's messages"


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


# --- wanting is not having (made-up examples, none from the dataset) ----------------------------

WANTED = "the user said they want this, not that they have it"


@pytest.mark.parametrize("evidence, content", [
    # House hunting.
    ("We're looking to buy a house in Bristol", "Owns a house in Bristol."),
    ("I've been house-hunting in Bristol for months", "Has a house in Bristol."),
    # Applying to a masters.
    ("I'm applying to a masters in data science at Edinburgh", "Is a masters student in data science at Edinburgh."),
    ("I applied for the data science masters at Edinburgh", "Studies data science at Edinburgh."),
    # Wanting to move city.
    ("I'm thinking about moving to Lisbon next year", "Lives in Lisbon."),
    ("we want to move to Lisbon", "Is based in Lisbon."),
    # Jobs and plans.
    ("I'm trying to get a nursing job at St Mary's", "Works as a nurse at St Mary's."),
    ("I'd love to open a cafe one day", "Runs a cafe."),
    ("I’m hoping to join the fire service", "Joined the fire service."),  # curly apostrophe
])
def test_a_wish_stated_as_a_fact_is_held_back(evidence, content):
    assert wish_problem(content, evidence) == WANTED


@pytest.mark.parametrize("evidence, content", [
    # Stored as what it is: a search, an application, a plan.
    ("We're looking to buy a house in Bristol", "Is looking to buy a house in Bristol."),
    ("I'm applying to a masters in data science at Edinburgh", "Is applying to a masters in data science at Edinburgh."),
    ("I'm thinking about moving to Lisbon next year", "Is thinking about moving to Lisbon next year."),
    ("I'm applying to a masters in data science at Edinburgh", "Is a prospective masters student at Edinburgh."),
    # A real fact said next to a wish, in the same sentence or the next one.
    ("I'm a nurse and I'm looking for a flat in Leeds", "Works as a nurse."),
    ("I live in Leeds and I'm looking for a flat in Leeds", "Lives in Leeds."),
    ("I want to practise more. I'm an intermediate Spanish speaker", "Is an intermediate Spanish speaker."),
    ("I teach maths and I'm thinking about a career change", "Works as a maths teacher."),
    # No wish in the quote at all.
    ("I moved to Lisbon last week", "Lives in Lisbon."),
    ("we bought a house in Bristol", "Owns a house in Bristol."),
    ("I started my masters at Edinburgh in September", "Is a masters student at Edinburgh."),
    # A request to the assistant is not a wish about the user's life.
    ("I want you to remember that I live in Lisbon", "Lives in Lisbon."),
    # Preferences aren't worded as facts about what the user has.
    ("I want to keep everything in miles", "Prefers distances in miles."),
])
def test_wishes_stored_as_wishes_and_real_facts_pass(evidence, content):
    assert wish_problem(content, evidence) is None


def test_is_wish_spots_memories_worded_as_wishes():
    assert is_wish("Is thinking about moving to Lisbon.")
    assert is_wish("Is looking to buy a house in Bristol.")
    assert not is_wish("Lives in Lisbon.")
