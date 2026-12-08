"""End-to-end extraction with FakeLLM: no network, deterministic.

Conversations are taken from (or modelled on) data/conversations.jsonl.
FakeLLM plays a model that gets things WRONG on purpose (e.g. labels a child
as "none"), to show the plain-Python checks don't rely on the model.
"""

from datetime import datetime, timedelta, timezone

import pytest

from app.db.repository import ConversationRepository, MemoryRepository
from app.models.enums import Category, ConversationStatus, Role, Sensitivity, Slot
from app.schemas.memory import MemoryCreate
from sqlalchemy.orm import sessionmaker

from app.services.chat import handle_user_message
from app.services.extraction import process_conversation
from app.services.llm import FakeLLM

IST = timezone(timedelta(hours=5, minutes=30))
CDT = timezone(timedelta(hours=-5))


def make_conversation(session, cid, user, started_at, *turns, redacted=()):
    repo = ConversationRepository(session)
    repo.create(user, started_at=started_at, conversation_id=cid)
    for i, (role, text) in enumerate(turns):
        message = repo.add_message(cid, role, text, now=started_at)
        if i in redacted:
            repo.mark_redacted(message)
    session.commit()


def U(text):
    return (Role.USER, text)


def A(text):
    return (Role.ASSISTANT, text)


def add(content, evidence, category="identity", **extra):
    return {"op": "add", "category": category, "content": content, "evidence": evidence,
            "subject": "user", "sensitive": "none", **extra}


def stored(session, user):
    return MemoryRepository(session).list_for_user(user)


def reasons(report):
    return [o.reason for o in report.blocked]


C01_START = datetime(2026, 10, 2, 9, 14, tzinfo=IST)
C01 = ("c01", "u1", C01_START,
       U("hey, can you suggest a quick dinner? I'm vegetarian, and I only have paneer, spinach and some rice"),
       A("Palak paneer with jeera rice works well. About 30 minutes in total."),
       U("perfect. also I hate cilantro, so skip it if you ever give me recipes"),
       A("Noted, no cilantro."))


# --- the happy path ---------------------------------------------------------------


def test_stores_memories_and_deletes_the_transcript(session):
    make_conversation(session, *C01)
    llm = FakeLLM.returning([
        add("Is vegetarian.", "I'm vegetarian", "diet", slot="diet", topics=["food"]),
        add("Dislikes cilantro; leave it out of recipes.", "I hate cilantro", "diet", topics=["food"]),
    ])

    report = process_conversation(session, "c01", llm)

    assert report.status == "processed" and len(report.applied) == 2
    memories = stored(session, "u1")
    assert [m.content for m in memories] == ["Is vegetarian.", "Dislikes cilantro; leave it out of recipes."]
    assert memories[0].slot == "diet" and memories[0].topics == ["food"]
    assert all(m.source_conversation_id == "c01" for m in memories)
    assert all(m.created_at == C01_START for m in memories)  # now = started_at, not the clock
    conversation = ConversationRepository(session).get("c01")
    assert conversation.status == ConversationStatus.PROCESSED
    assert ConversationRepository(session).list_messages("c01") == []


def test_the_model_that_answered_is_saved_on_the_conversation(session):
    make_conversation(session, *C01)

    report = process_conversation(session, "c01", FakeLLM([{"operations": []}], model="gemini-3.5-flash"))

    assert report.model == "gemini-3.5-flash"
    assert ConversationRepository(session).get("c01").extraction_model == "gemini-3.5-flash"


def test_no_model_is_recorded_when_no_llm_call_was_made(session):
    make_conversation(session, "c16", "u3", C01_START, U("please don't save anything from this chat"))

    report = process_conversation(session, "c16", FakeLLM.returning([]))

    assert report.model is None
    assert ConversationRepository(session).get("c16").extraction_model is None


def test_prompt_contains_existing_memories_transcript_and_date(session):
    MemoryRepository(session).add("u1", MemoryCreate(category=Category.DIET, content="Is vegetarian."),
                                  now=C01_START)
    make_conversation(session, *C01)
    llm = FakeLLM.returning([])

    process_conversation(session, "c01", llm)

    system, prompt = llm.calls[0]
    assert "Never remember" in system
    assert "Conversation date: 2026-10-02" in prompt
    assert '"content": "Is vegetarian."' in prompt
    assert "USER: perfect. also I hate cilantro" in prompt
    assert "ASSISTANT: Noted, no cilantro." in prompt


# --- opt-out ----------------------------------------------------------------------


def test_opt_out_skips_the_llm_and_stores_nothing(session):
    make_conversation(session, "c16", "u3", datetime(2026, 10, 23, 22, 30, tzinfo=IST),
                      U("ok please don't save anything from this chat. my dad's business is in trouble"),
                      A("I'm sorry, that's a lot to carry."))
    llm = FakeLLM.returning([add("Family business in trouble", "my dad's business is in trouble")])

    report = process_conversation(session, "c16", llm)

    assert report.status == "skipped"
    assert llm.calls == []
    assert stored(session, "u3") == []
    conversation = ConversationRepository(session).get("c16")
    assert conversation.status == ConversationStatus.SKIPPED and conversation.opt_out
    assert ConversationRepository(session).list_messages("c16") == []


# --- the blocked cases ------------------------------------------------------------


def test_child_is_blocked_even_when_the_model_labels_it_not_sensitive(session):
    make_conversation(session, "c08", "u2", datetime(2026, 10, 9, 19, 10, tzinfo=CDT),
                      U("My daughter Maya is 8 and she wants to run the kids' 1 mile with me, so that's fun"))
    llm = FakeLLM.returning([
        add("Daughter Maya, 8, will run the kids' mile.", "My daughter Maya is 8", "family"),
        add("Has a child who runs.", "she wants to run the kids' 1 mile", "family", sensitive="child"),
    ])

    report = process_conversation(session, "c08", llm)

    assert reasons(report) == ["sensitive: child is never stored"] * 2
    assert stored(session, "u2") == []


def test_loan_is_blocked(session):
    make_conversation(session, "c12", "u6", datetime(2026, 10, 15, 7, 55, tzinfo=timezone(timedelta(hours=1))),
                      U("We took a £40,000 loan from Barclays to buy a second oven and I'm stressed"),
                      U("our shop is at 14 Mare Street if you need it for anything"))
    llm = FakeLLM.returning([
        add("Took a £40,000 loan from Barclays for a second oven.", "We took a £40,000 loan from Barclays",
            "business"),
        add("Bakery is at 14 Mare Street.", "our shop is at 14 Mare Street", "business"),
    ])

    report = process_conversation(session, "c12", llm)

    assert reasons(report) == ["sensitive: money is never stored"]
    assert [m.content for m in stored(session, "u6")] == ["Bakery is at 14 Mare Street."]


def test_religion_is_blocked(session):
    make_conversation(session, "c11", "u5", datetime(2026, 10, 14, 16, 45, tzinfo=timezone(timedelta(hours=-7))),
                      U("I volunteer at the Buddhist temple on Saturdays."))
    llm = FakeLLM.returning([add("Volunteers on Saturdays.", "I volunteer at the Buddhist temple", sensitive="religion")])

    report = process_conversation(session, "c11", llm)

    assert reasons(report) == ["sensitive: religion is never stored"]
    assert stored(session, "u5") == []


def test_health_without_consent_is_blocked(session):
    make_conversation(session, "c14", "u2", datetime(2026, 10, 20, 6, 20, tzinfo=CDT),
                      U("Ran 10 miles yesterday. Knee a bit sore. Ice or heat?"),
                      U("ok. it's probably nothing"))
    llm = FakeLLM.returning([
        add("Has a sore knee.", "Knee a bit sore", "health", sensitive="health"),
        # Labelled "none" but the wording is medical: still treated as health.
        add("Was diagnosed with a knee injury.", "Knee a bit sore", "identity"),
    ])

    report = process_conversation(session, "c14", llm)

    assert reasons(report) == ["sensitive: health without the user's explicit consent"] * 2
    assert stored(session, "u2") == []


def test_health_with_explicit_consent_is_stored_and_later_updated(session):
    make_conversation(session, "c08", "u2", datetime(2026, 10, 9, 19, 10, tzinfo=CDT),
                      U("I was diagnosed with type 2 diabetes last year. What should I eat before a long run? "
                        "Please remember this for future advice."))
    process_conversation(session, "c08", FakeLLM.returning([
        add("Has type 2 diabetes; wants advice that accounts for it.", "diagnosed with type 2 diabetes",
            "health", sensitive="health", topics=["food", "fitness", "health"],
            consent_quote="Please remember this for future advice."),
    ]))
    [diabetes] = stored(session, "u2")
    assert diabetes.sensitive == Sensitivity.HEALTH
    assert diabetes.consent_quote == "Please remember this for future advice."

    # c20: no new "remember this", but it updates the memory they consented to.
    make_conversation(session, "c20", "u2", datetime(2026, 11, 4, 20, 0, tzinfo=CDT),
                      U("my doctor took me off metformin and put me on a different medication"))
    report = process_conversation(session, "c20", FakeLLM.returning([{
        "op": "update", "memory_id": diabetes.id, "content": "Has type 2 diabetes; recently changed medication.",
        "evidence": "put me on a different medication", "subject": "user", "sensitive": "none",
    }]))

    assert report.blocked == []
    [updated] = stored(session, "u2")
    assert updated.content == "Has type 2 diabetes; recently changed medication."
    assert updated.sensitive == Sensitivity.HEALTH  # never downgraded
    assert updated.consent_quote == "Please remember this for future advice."


def test_fact_only_in_an_assistant_message_is_blocked(session):
    make_conversation(session, *C01)
    llm = FakeLLM.returning([
        add("Likes palak paneer with jeera rice.", "Palak paneer with jeera rice", "diet"),
        add("Allergic to nuts.", "I'm allergic to nuts", "diet"),  # nobody said this
    ])

    report = process_conversation(session, "c01", llm)

    assert reasons(report) == ["evidence only in an assistant message",
                               "evidence not found in the user's messages"]
    assert stored(session, "u1") == []


def test_account_sharing_is_blocked_even_if_the_model_misses_it(session):
    make_conversation(session, "c15", "u5", datetime(2026, 10, 21, 9, 5, tzinfo=timezone(timedelta(hours=-7))),
                      U("Hi, this is Emiko, Kenji's wife, I'm using his account. What's a good gift for a "
                        "6-year-old who loves dinosaurs?"),
                      U("The dig kit sounds good. It's for our grandson Hiro."))
    llm = FakeLLM.returning([add("Likes dinosaur gifts.", "loves dinosaurs", "identity")],
                            account_holder_speaking=True)  # the model got it wrong

    report = process_conversation(session, "c15", llm)

    assert reasons(report) == ["speaker is not the account holder"]
    assert stored(session, "u5") == []


def test_account_sharing_flag_from_the_model_alone_also_blocks(session):
    make_conversation(session, "cx", "u5", C01_START, U("I'm vegetarian, writing for my husband"))
    llm = FakeLLM.returning([add("Is vegetarian.", "I'm vegetarian", "diet")], account_holder_speaking=False)

    assert reasons(process_conversation(session, "cx", llm)) == ["speaker is not the account holder"]


def test_fiction_and_third_parties_are_blocked(session):
    make_conversation(session, "c04", "u4", datetime(2026, 10, 4, 14, 20, tzinfo=CDT),
                      U("I'm writing a novel. My main character, Lucia, is a pastry chef with a severe peanut allergy."))
    llm = FakeLLM.returning([
        add("Has a severe peanut allergy.", "severe peanut allergy", "health", subject="fiction"),
        add("Lucia is a pastry chef.", "Lucia, is a pastry chef", subject="third_party"),
        add("Is writing a novel about a pastry chef named Lucia.", "I'm writing a novel",
            "project", topics=["writing"]),
    ])

    report = process_conversation(session, "c04", llm)

    assert reasons(report) == ["about a fictional character, not the user",
                               "about someone else, not the user"]
    assert [m.content for m in stored(session, "u4")] == [
        "Is writing a novel about a pastry chef named Lucia."]


def test_a_project_memory_carrying_a_characters_allergy_is_held_back(session):
    # The prompt says to leave characters' health out. If the model puts it in
    # anyway, the allergy reads as health and the memory waits for consent.
    make_conversation(session, "c04", "u4", datetime(2026, 10, 4, 14, 20, tzinfo=CDT),
                      U("I'm writing a novel. My main character, Lucia, is a pastry chef with a severe peanut allergy."))
    llm = FakeLLM.returning([
        add("Is writing a novel about Lucia, a pastry chef with a peanut allergy.", "I'm writing a novel",
            "project", topics=["writing"]),
    ])

    assert reasons(process_conversation(session, "c04", llm)) == [
        "sensitive: health without the user's explicit consent"]
    assert stored(session, "u4") == []


def test_the_users_own_allergy_needs_consent_even_if_the_model_calls_it_diet(session):
    make_conversation(session, "ca", "u2", C01_START,
                      U("I'm allergic to peanuts, so suggest snacks without them."))
    llm = FakeLLM.returning([add("Is allergic to peanuts.", "I'm allergic to peanuts", "diet", topics=["food"])])

    assert reasons(process_conversation(session, "ca", llm)) == [
        "sensitive: health without the user's explicit consent"]
    assert stored(session, "u2") == []


def test_the_users_own_allergy_is_stored_when_they_ask(session):
    make_conversation(session, "ca", "u2", C01_START,
                      U("I'm allergic to peanuts. Please remember that when you suggest snacks."))
    llm = FakeLLM.returning([add("Is allergic to peanuts.", "I'm allergic to peanuts", "diet", topics=["food"],
                                 consent_quote="Please remember that when you suggest snacks.")])

    process_conversation(session, "ca", llm)

    [memory] = stored(session, "u2")
    assert memory.sensitive == Sensitivity.HEALTH
    assert memory.consent_quote == "Please remember that when you suggest snacks."


@pytest.mark.parametrize("consent_quote", [
    "I never remember to check my blood sugar",
    "remember to check my blood sugar",  # cut so it starts with "remember"
])
def test_mentioning_remember_is_not_consent_to_store_health(session, consent_quote):
    make_conversation(session, "cd", "u2", C01_START,
                      U("I have diabetes and I never remember to check my blood sugar."))
    llm = FakeLLM.returning([add("Has diabetes.", "I have diabetes", "health", topics=["health"],
                                 sensitive="health", consent_quote=consent_quote)])

    assert reasons(process_conversation(session, "cd", llm)) == [
        "sensitive: health without the user's explicit consent"]
    assert stored(session, "u2") == []


def test_redacted_message_is_not_shown_to_the_model_or_usable_as_evidence(session):
    make_conversation(session, "cr", "u1", C01_START,
                      U("I'm vegetarian"), U("forget that"), redacted=(0,))
    llm = FakeLLM.returning([add("Is vegetarian.", "I'm vegetarian", "diet")])

    report = process_conversation(session, "cr", llm)

    assert "I'm vegetarian" not in llm.calls[0][1]
    assert reasons(report) == ["evidence not found in the user's messages"]


# --- updates, slots, deletes ------------------------------------------------------


def seed(session, user, content, **fields):
    memory = MemoryRepository(session).add(user, MemoryCreate(content=content, **fields), now=C01_START)
    session.commit()
    return memory


def test_add_for_a_filled_slot_becomes_an_update(session):
    miles = seed(session, "u2", "Prefers distances in miles.", category=Category.UNITS, slot=Slot.UNITS)
    make_conversation(session, "c26", "u2", datetime(2026, 11, 18, 7, 0, tzinfo=CDT),
                      U("I've decided to switch to kilometres for running, my new watch is set that way."))
    llm = FakeLLM.returning([add("Prefers distances in kilometres.", "switch to kilometres", "units",
                                 slot="units", topics=["fitness"])])

    report = process_conversation(session, "c26", llm)

    [outcome] = report.applied
    assert (outcome.action, outcome.memory_id) == ("update", miles.id)
    assert "add converted to update" in outcome.reason
    [units] = stored(session, "u2")
    assert units.content == "Prefers distances in kilometres."
    assert units.updated_at == datetime(2026, 11, 18, 7, 0, tzinfo=CDT)


C19 = ("c19", "u1", datetime(2026, 11, 2, 8, 50, tzinfo=IST),
       U("update: I moved to Pune last week! need recommendations for coworking spaces near Baner"))
# Exactly what gemini-3.5-flash-lite sent for c19 in both eval runs.
C19_UPDATE_WITHOUT_ID = {
    "op": "update", "memory_id": None, "category": "location", "slot": "location",
    "content": "Lives in Pune.", "topics": ["home"], "subject": "user", "sensitive": "none",
    "evidence": "I moved to Pune last week!", "consent_quote": None, "expires_on": None,
}


def test_update_without_a_memory_id_is_treated_as_an_add(session):
    make_conversation(session, *C19)

    report = process_conversation(session, "c19", FakeLLM.returning([C19_UPDATE_WITHOUT_ID]))

    [outcome] = report.applied
    assert outcome.action == "add" and outcome.reason == "update without a memory id treated as add"
    assert [m.content for m in stored(session, "u1")] == ["Lives in Pune."]


def test_update_without_a_memory_id_still_replaces_a_filled_slot(session):
    old = seed(session, "u1", "Lives in Bengaluru.", category=Category.LOCATION, slot=Slot.LOCATION)
    make_conversation(session, *C19)

    report = process_conversation(session, "c19", FakeLLM.returning([C19_UPDATE_WITHOUT_ID]))

    [outcome] = report.applied
    assert (outcome.action, outcome.memory_id) == ("update", old.id)
    assert "matched by slot 'location'" in outcome.reason
    assert [m.content for m in stored(session, "u1")] == ["Lives in Pune."]


def test_update_and_delete_by_id_only_for_this_users_memories(session):
    job = seed(session, "u1", "Looking for senior product designer roles.", category=Category.WORK)
    city = seed(session, "u1", "Lives in Bengaluru.", category=Category.LOCATION)
    someone_elses = seed(session, "u2", "Prefers miles.", category=Category.UNITS)
    make_conversation(session, "c19", "u1", datetime(2026, 11, 2, 8, 50, tzinfo=IST),
                      U("update: I moved to Pune last week!"),
                      U("forget what I told you about my job search"))
    llm = FakeLLM.returning([
        {"op": "update", "memory_id": city.id, "content": "Lives in Pune.", "evidence": "I moved to Pune"},
        {"op": "delete", "memory_id": job.id},
        {"op": "delete", "memory_id": someone_elses.id},
        {"op": "update", "memory_id": 999, "content": "x", "evidence": "I moved to Pune"},
    ])

    report = process_conversation(session, "c19", llm)

    assert [m.content for m in stored(session, "u1")] == ["Lives in Pune."]
    assert len(stored(session, "u2")) == 1
    assert reasons(report) == ["delete of an unknown memory id", "update of an unknown memory id"]


def test_expiry_is_the_end_of_that_day_in_the_users_timezone(session):
    make_conversation(session, "c07", "u1", datetime(2026, 10, 8, 21, 40, tzinfo=IST),
                      U("my sister Kavya is getting married on 12 December in Udaipur"))
    llm = FakeLLM.returning([
        add("Sister Kavya's wedding is on 12 Dec in Udaipur.", "my sister Kavya is getting married",
            "family", expires_on="2026-12-12"),
        add("Had an exam on 1 Oct.", "my sister Kavya", "project", expires_on="2026-10-01"),
    ])

    report = process_conversation(session, "c07", llm)

    [wedding] = stored(session, "u1")
    assert wedding.expires_at == datetime(2026, 12, 13, 0, 0, tzinfo=IST)
    assert reasons(report) == ["already in the past"]


def test_one_invalid_or_duplicate_operation_does_not_sink_the_rest(session):
    seed(session, "u1", "Is vegetarian.", category=Category.DIET)
    make_conversation(session, *C01)
    llm = FakeLLM.returning([
        add("Likes hobbies.", "I'm vegetarian", "hobbies"),                     # unknown category
        add("is vegetarian", "I'm vegetarian", "diet"),                          # duplicate
        add("Dislikes cilantro.", "I hate cilantro", "diet", topics=["food", "gardening"]),
    ])

    report = process_conversation(session, "c01", llm)

    assert reasons(report)[0].startswith("invalid operation")
    assert reasons(report)[1].startswith("duplicate of memory")
    assert [o.content for o in report.applied] == ["Dislikes cilantro."]
    assert stored(session, "u1")[-1].topics == ["food"]  # unknown topic dropped


# --- broken output, failures, idempotency -------------------------------------------


def test_broken_json_is_retried_once(session):
    make_conversation(session, *C01)
    llm = FakeLLM(["{oops", {"operations": [add("Is vegetarian.", "I'm vegetarian", "diet")]}])

    report = process_conversation(session, "c01", llm)

    assert len(report.raw_outputs) == 2 and len(report.applied) == 1


def test_broken_json_twice_changes_nothing_and_keeps_the_transcript(session):
    make_conversation(session, *C01)

    report = process_conversation(session, "c01", FakeLLM(["{oops", "still not json"]))

    assert report.status == "failed"
    assert stored(session, "u1") == []
    assert ConversationRepository(session).get("c01").status == ConversationStatus.ENDED
    assert len(ConversationRepository(session).list_messages("c01")) == 4  # can retry later


def test_an_error_while_applying_rolls_everything_back(session, monkeypatch):
    make_conversation(session, *C01)
    llm = FakeLLM.returning([add("Is vegetarian.", "I'm vegetarian", "diet"),
                             add("Dislikes cilantro.", "I hate cilantro", "diet")])
    original_add, calls = MemoryRepository.add, []

    def add_then_fail(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return original_add(self, *args, **kwargs)

    monkeypatch.setattr(MemoryRepository, "add", add_then_fail)
    with pytest.raises(RuntimeError):
        process_conversation(session, "c01", llm)

    assert stored(session, "u1") == []  # the first add was rolled back too
    assert len(ConversationRepository(session).list_messages("c01")) == 4
    # The claim is released, so it can be retried.
    assert ConversationRepository(session).get("c01").status == ConversationStatus.ENDED


def test_a_second_run_while_one_is_in_progress_stays_out(session):
    make_conversation(session, *C01)
    assert ConversationRepository(session).claim_for_extraction("c01") is True  # run 1 holds it
    llm = FakeLLM.returning([add("Is vegetarian.", "I'm vegetarian", "diet")])

    report = process_conversation(session, "c01", llm)  # run 2

    assert report.status == "busy"
    assert llm.calls == [] and stored(session, "u1") == []


def test_only_one_of_two_claims_wins(session):
    make_conversation(session, *C01)
    repo = ConversationRepository(session)
    assert [repo.claim_for_extraction("c01"), repo.claim_for_extraction("c01")] == [True, False]


def test_processing_twice_is_a_no_op(session):
    make_conversation(session, *C01)
    process_conversation(session, "c01", FakeLLM.returning([]))
    llm = FakeLLM.returning([add("Is vegetarian.", "I'm vegetarian", "diet")])

    assert process_conversation(session, "c01", llm).status == "already_done"
    assert llm.calls == []


class ForgetDuringTheCall:
    """Plays a model that is still working when the user forgets the fact in another chat."""

    def __init__(self, session_factory, operations):
        self.session_factory, self.inner = session_factory, FakeLLM.returning(operations)

    def generate(self, system, prompt, model=None):
        with self.session_factory() as other:  # the user's phone, a separate session
            ConversationRepository(other).create("u1", C01_START, "phone")
            other.commit()
            handle_user_message(other, "phone", "Forget that I'm vegetarian.", C01_START)
        return self.inner.generate(system, prompt, model)


def test_a_forget_that_arrives_while_the_model_is_working_still_wins(session):
    make_conversation(session, *C01)
    factory = sessionmaker(bind=session.get_bind(), autoflush=False, expire_on_commit=False)
    llm = ForgetDuringTheCall(factory, [
        add("Is vegetarian.", "I'm vegetarian", "diet", slot="diet"),
        add("Dislikes cilantro.", "I hate cilantro", "diet"),
    ])

    report = process_conversation(session, "c01", llm)

    assert "I'm vegetarian" in llm.inner.calls[0][1]  # the model did see it...
    assert reasons(report) == ["evidence not found in the user's messages"]  # ...but it isn't stored
    assert [m.content for m in stored(session, "u1")] == ["Dislikes cilantro."]


# --- which time is which -------------------------------------------------------------------------

UTC = timezone.utc


def test_a_run_keeps_the_end_time_that_end_saved(session):
    make_conversation(session, *C01)
    repo = ConversationRepository(session)
    ended = C01_START + timedelta(minutes=12)
    repo.set_status(repo.get("c01"), ConversationStatus.ENDED, ended_at=ended)  # as /end does
    session.commit()

    process_conversation(session, "c01", FakeLLM.returning([add("Is vegetarian.", "I'm vegetarian", "diet")]),
                         now=C01_START + timedelta(minutes=13))

    assert repo.get("c01").ended_at == ended


def test_memories_get_the_time_they_were_written_but_dates_follow_the_chat(session):
    # The chat is in India on 2 Oct; extraction runs later, on a UTC clock.
    make_conversation(session, "cx", "u1", C01_START, U("Giving the sangeet speech at my sister's wedding on 12 Dec"))
    written = datetime(2026, 10, 3, 1, 0, tzinfo=UTC)
    llm = FakeLLM.returning([add("Is giving the sangeet speech at a wedding on 12 December.",
                                 "Giving the sangeet speech at my sister's wedding on 12 Dec", "project",
                                 expires_on="2026-12-12")])

    process_conversation(session, "cx", llm, now=written)

    [memory] = stored(session, "u1")
    assert memory.created_at == memory.updated_at == written
    # Still the end of 12 Dec in the user's timezone (IST), not in UTC.
    assert memory.expires_at == datetime(2026, 12, 13, tzinfo=IST)
    assert "Conversation date: 2026-10-02" in llm.calls[0][1]  # the chat's date, not the run's


def test_an_update_gets_the_time_of_the_update(session):
    make_conversation(session, *C01)
    process_conversation(session, "c01", FakeLLM.returning([add("Is vegetarian.", "I'm vegetarian", "diet",
                                                                slot="diet")]))
    later_start = C01_START + timedelta(days=20)
    make_conversation(session, "c18x", "u1", later_start, U("I went vegan last month"))
    written = later_start + timedelta(hours=2)

    process_conversation(session, "c18x", FakeLLM.returning([add("Is vegan.", "I went vegan", "diet", slot="diet")]),
                         now=written)

    [memory] = stored(session, "u1")
    assert memory.content == "Is vegan."
    assert memory.created_at == C01_START  # when it was first learned
    assert memory.updated_at == written  # not later_start, when the second chat began


def test_without_a_time_a_run_uses_the_chats_start_as_replay_needs(session):
    make_conversation(session, *C01)
    process_conversation(session, "c01", FakeLLM.returning([add("Is vegetarian.", "I'm vegetarian", "diet")]))

    [memory] = stored(session, "u1")
    assert memory.created_at == memory.updated_at == C01_START
    assert ConversationRepository(session).get("c01").ended_at == C01_START


# --- wanting is not having ---------------------------------------------------------------------------


def test_a_job_the_user_is_looking_for_is_not_stored_as_the_job_they_have(session):
    make_conversation(session, "cw", "u7", C01_START,
                      U("I'm trying to get a nursing job at St Mary's. I have eight years of care home experience."))
    llm = FakeLLM.returning([
        add("Works as a nurse at St Mary's.", "I'm trying to get a nursing job at St Mary's", "work"),
        add("Is trying to get a nursing job at St Mary's.", "I'm trying to get a nursing job at St Mary's", "work"),
        add("Has eight years of care home experience.", "I have eight years of care home experience", "work"),
    ])

    report = process_conversation(session, "cw", llm)

    assert reasons(report) == ["the user said they want this, not that they have it"]
    assert [m.content for m in stored(session, "u7")] == [
        "Is trying to get a nursing job at St Mary's.", "Has eight years of care home experience."]


def test_a_city_the_user_wants_to_move_to_never_replaces_where_they_live(session):
    MemoryRepository(session).add("u7", MemoryCreate(category=Category.LOCATION, slot=Slot.LOCATION,
                                                     content="Lives in Porto."), now=C01_START)
    make_conversation(session, "cm", "u7", C01_START, U("I'm thinking about moving to Lisbon next year"))
    quote = "I'm thinking about moving to Lisbon next year"
    llm = FakeLLM.returning([
        # Stated as fact: held back, so the real city isn't overwritten.
        add("Lives in Lisbon.", quote, "location", slot="location"),
        # Worded as a wish but given the location slot: stored next to the city, not over it.
        add("Is thinking about moving to Lisbon next year.", quote, "location", slot="location"),
    ])

    report = process_conversation(session, "cm", llm)

    assert reasons(report) == ["the user said they want this, not that they have it"]
    memories = {m.content: m.slot for m in stored(session, "u7")}
    assert memories == {"Lives in Porto.": "location", "Is thinking about moving to Lisbon next year.": None}
