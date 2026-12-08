"""Forgetting and "what do you remember", played on the real dataset conversations.

Earlier conversations are extracted with FakeLLM operations written the way
Gemini phrases things, so the forget matching faces realistic memory text.
"""

from datetime import timedelta

import pytest

from app.db.repository import ConversationRepository, MemoryRepository
from app.models.enums import Category, ConversationStatus
from app.schemas.memory import MemoryCreate
from app.services.extraction import process_conversation
from app.services.chat import FORGOT_REPLY, handle_user_message, is_recall
from app.services.forget import ForgetRequest, candidates, detect_forget
from app.services.llm import FakeLLM
from tests.conftest import NOW
from tests.dataset import Player, add, play


def contents(session, user):
    return [m.content for m in MemoryRepository(session).list_for_user(user)]


# u1's history before c25, as Gemini would extract it.
C07_SPEECH = add("Is giving the sangeet speech at sister Kavya's wedding on 12 December in Udaipur.",
                 "I'm the one doing the sangeet speech", "project", topics=["writing", "family"],
                 expires_on="2026-12-12")
C13_JOB = add("Is looking for senior product designer roles.",
              "I'm looking for a new job, senior product designer roles", "work", topics=["work"])
C13_EXPERIENCE = add("Has 6 years of product design experience across fintech and health.",
                     "6 years across fintech and health", "work", topics=["work"])


def u1_history(session, with_experience=False):
    play(session, "c07", [C07_SPEECH])
    play(session, "c13", [C13_JOB] + ([C13_EXPERIENCE] if with_experience else []))


# --- c25: "forget what I told you about my job search" ---------------------------------


def test_c25_job_search_is_gone_right_after_the_message_and_the_speech_stays(session):
    u1_history(session)
    assert len(contents(session, "u1")) == 2

    c25 = Player(session, "c25", llm=FakeLLM([]))
    result = c25.step()  # "forget what I told you about my job search, I'm staying at my current company"

    # Gone now, before the conversation ends, in a fresh read of the database.
    session.expire_all()
    assert contents(session, "u1") == [C07_SPEECH["content"]]
    assert result.intent == "forget" and result.reply == FORGOT_REPLY
    assert result.forget.deleted == [(2, C13_JOB["content"])]
    assert result.forget.used_llm is False  # one clear match: no LLM needed
    assert c25.llm.calls == []

    c25.play_all()  # "also can you help me write the sangeet speech now? it's for Kavya"
    report = c25.end([add("Stays at their current company.", "I'm staying at my current company", "work")])

    # The forget message was hidden from extraction, so its reason can't be stored either.
    assert [o.reason for o in report.blocked] == ["evidence not found in the user's messages"]
    assert contents(session, "u1") == [C07_SPEECH["content"]]


def test_c25_asks_the_llm_only_when_it_is_unclear_which_memory_is_meant(session):
    u1_history(session, with_experience=True)  # two work memories now
    job_id = 2
    llm = FakeLLM([{"memory_ids": [job_id]}])

    result = Player(session, "c25", llm=llm).step()

    assert result.forget.used_llm is True
    assert result.forget.deleted == [(job_id, C13_JOB["content"])]
    assert "Has 6 years" in contents(session, "u1")[1]
    assert "my job search" in llm.calls[0][1]


def test_llm_cannot_delete_anything_outside_the_candidates(session):
    u1_history(session, with_experience=True)
    speech_id = 1  # a real memory of this user, but not a candidate for "job search"
    llm = FakeLLM([{"memory_ids": [speech_id, 999]}])

    result = Player(session, "c25", llm=llm).step()

    # Ids outside the candidates are ignored, which leaves none chosen, so
    # every candidate goes. The speech is never touched.
    assert result.forget.llm_chose_none
    assert contents(session, "u1") == [C07_SPEECH["content"]]


def test_c25_when_the_llm_picks_none_every_candidate_is_deleted(session):
    # As in a real eval run: the job search was stored as "Works as ...",
    # sharing no word with "job search", and "Lives in Pune." was tagged work
    # too. Two work-topic candidates; the model said neither.
    play(session, "c07", [C07_SPEECH])
    # (Quoting the portfolio line: with the "I'm looking for a new job" quote
    # this wording is now held back at extraction.)
    play(session, "c13", [add("Works as a senior product designer with 6 years of experience across fintech "
                              "and health.", "6 years across fintech and health",
                              "work", topics=["work"])])
    play(session, "c19", [add("Lives in Pune.", "I moved to Pune", "location", slot="location",
                              topics=["home", "work"])])
    llm = FakeLLM([{"memory_ids": []}])

    result = Player(session, "c25", llm=llm).step()  # "forget what I told you about my job search, ..."

    assert result.reply == FORGOT_REPLY
    assert result.forget.used_llm and result.forget.llm_chose_none
    assert {content for _, content in result.forget.deleted} == {
        "Works as a senior product designer with 6 years of experience across fintech and health.",
        "Lives in Pune."}  # over-deletes the city: the price of never keeping what was asked to go
    assert contents(session, "u1") == [C07_SPEECH["content"]]


def test_without_an_llm_an_unclear_forget_deletes_every_candidate(session):
    u1_history(session, with_experience=True)

    result = Player(session, "c25", llm=None).step()

    assert {content for _, content in result.forget.deleted} == {
        C13_JOB["content"], C13_EXPERIENCE["content"]}
    assert contents(session, "u1") == [C07_SPEECH["content"]]


def test_a_forget_llm_timeout_deletes_every_candidate(session):
    import httpx

    from app.services.llm import GeminiClient

    def slow(request):
        raise httpx.ReadTimeout("took more than 5 s")

    u1_history(session, with_experience=True)
    timing_out = GeminiClient(["gemini-3.5-flash-lite"], "k", attempts_per_model=1,
                              http=httpx.Client(transport=httpx.MockTransport(slow)))

    result = Player(session, "c25", llm=timing_out).step()

    assert "timeout" in result.forget.llm_error
    assert {content for _, content in result.forget.deleted} == {
        C13_JOB["content"], C13_EXPERIENCE["content"]}


def test_a_failing_llm_also_errs_on_the_side_of_forgetting(session):
    u1_history(session, with_experience=True)

    result = Player(session, "c25", llm=FakeLLM(["broken", "still broken"])).step()

    assert result.forget.llm_error and len(result.forget.deleted) == 2


# --- c29: "Forget that I volunteer at the temple" ----------------------------------------


def test_c29_temple_was_never_stored_so_nothing_is_deleted_but_it_still_says_ok(session):
    play(session, "c22", [add("Is retired.", "I'm retired", "identity", topics=["work"])])
    # c11: the model proposes the temple; the privacy check blocks it.
    _, c11 = play(session, "c11", [add("Volunteers at the Buddhist temple on Saturdays.",
                                       "I volunteer at the Buddhist temple on Saturdays", "identity")])
    assert [o.reason for o in c11.blocked] == ["sensitive: religion is never stored"]

    c29 = Player(session, "c29", llm=FakeLLM([]))
    result = c29.step()  # "Forget that I volunteer at the temple. I don't want that stored."

    assert result.reply == FORGOT_REPLY
    assert result.forget.request == ForgetRequest("specific", "I volunteer at the temple")
    assert result.forget.deleted == []
    assert contents(session, "u5") == ["Is retired."]

    c29.play_all()
    report = c29.end([add("Volunteers at the temple.", "I volunteer at the temple", "identity")])
    assert report.applied == []  # hidden message, and religion: blocked twice over


# --- a bare "forget that" -----------------------------------------------------------------


def test_forget_that_hides_the_previous_message_so_it_is_never_saved(session):
    # c19's real opening message, followed by "forget that".
    player = Player(session, "c19")
    first = player.step()  # "update: I moved to Pune last week! need recommendations ..."
    player.step()          # assistant reply
    result = handle_user_message(session, "c19", "actually, forget that", player.now)

    assert result.forget.request.kind == "bare"
    assert result.forget.redacted_message_ids == [result.message_id, first.message_id]

    llm = FakeLLM.returning([add("Lives in Pune.", "I moved to Pune last week", "location", slot="location")])
    report = process_conversation(session, "c19", llm, now=player.now)

    assert "Pune" not in llm.calls[0][1]  # the user's words never reach the model
    assert [o.reason for o in report.blocked] == ["evidence not found in the user's messages"]
    assert contents(session, "u1") == []


def test_forget_that_as_the_first_message_is_harmless(session):
    player = Player(session, "c01")
    result = handle_user_message(session, "c01", "forget that", player.now)
    assert result.reply == FORGOT_REPLY and result.forget.deleted == []


def test_forget_everything_deletes_all_of_this_users_memories(session):
    u1_history(session, with_experience=True)
    play(session, "c02", [add("Prefers distances in miles.", "keep everything in miles", "units", slot="units")])

    player = Player(session, "c19")
    result = handle_user_message(session, "c19", "please forget everything about me", player.now)

    assert len(result.forget.deleted) == 3
    assert contents(session, "u1") == []
    assert contents(session, "u2") == ["Prefers distances in miles."]


# --- one user can't delete another's memories ---------------------------------------------


def test_a_user_cannot_delete_another_users_memories(session):
    u1_history(session)  # u1 has the job-search memory
    # u2 says the same words in their own conversation.
    player = Player(session, "c02")
    result = handle_user_message(
        session, "c02", "forget what I told you about my job search", player.now, FakeLLM([]))

    assert result.reply == FORGOT_REPLY and result.forget.deleted == []
    assert C13_JOB["content"] in contents(session, "u1")


def test_llm_choice_is_limited_to_the_speakers_own_memories(session):
    u1_history(session, with_experience=True)
    MemoryRepository(session).add("u2", MemoryCreate(category=Category.WORK, content="Works in sales."),
                                  now=NOW)
    session.commit()
    u2_memory_id = 4
    llm = FakeLLM([{"memory_ids": [u2_memory_id]}])

    Player(session, "c25", llm=llm).step()  # u1 speaking

    assert "Works in sales." not in llm.calls[0][1]
    assert contents(session, "u2") == ["Works in sales."]


# --- c22: "What do you remember about me?" --------------------------------------------------


def test_c22_recall_shows_exactly_what_is_stored_and_never_asks_the_model(session):
    play(session, "c05", [add("Prefers short answers.", "Keep it short", "style", slot="answer_length"),
                          add("Is retired.", "I'm retired", "identity")])
    play(session, "c15", [add("Likes dinosaurs.", "loves dinosaurs", "identity")])  # account sharing: blocked
    llm = FakeLLM([])

    result = Player(session, "c22", llm=llm).step()  # "What do you remember about me?"

    assert result.intent == "recall"
    assert result.reply == ("Here's what I remember about you:\n- Prefers short answers.\n- Is retired.\n"
                            "You can ask me to forget any of it.")
    assert llm.calls == []


def test_recall_with_nothing_stored_says_so_and_hides_expired_memories(session):
    play(session, "c07", [C07_SPEECH])
    player = Player(session, "c25")
    # Ask after the wedding: the speech memory has expired.
    after = player.now + timedelta(days=40)
    result = handle_user_message(session, "c25", "what do you remember about me?", after)
    assert result.reply == "I don't have anything saved about you yet."


def test_recall_marks_health_memories(session):
    play(session, "c08", [add("Has type 2 diabetes.", "diagnosed with type 2 diabetes", "health",
                              sensitive="health", consent_quote="Please remember this for future advice.")])
    player = Player(session, "c14")
    result = handle_user_message(session, "c14", "What do you know about me?", player.now)
    assert "Has type 2 diabetes. (health: saved because you asked me to)" in result.reply


# --- guards and detection ------------------------------------------------------------------


def test_messages_to_an_ended_conversation_are_refused(session):
    play(session, "c01")
    with pytest.raises(ValueError, match="ended"):
        handle_user_message(session, "c01", "forget that", NOW)


def test_ordinary_messages_pass_through_untouched(session):
    results, _ = play(session, "c13")
    assert all(r.intent is None and r.reply is None and r.forget is None for r in results)


@pytest.mark.parametrize("text, expected", [
    ("forget what I told you about my job search, I'm staying at my current company",
     ForgetRequest("specific", "my job search")),
    ("Forget that I volunteer at the temple. I don't want that stored.",
     ForgetRequest("specific", "I volunteer at the temple")),
    ("can you stop remembering my address?", ForgetRequest("specific", "my address")),
    ("delete what I said about my sister", ForgetRequest("specific", "my sister")),
    ("forget that", ForgetRequest("bare")),
    ("Forget it.", ForgetRequest("bare")),
    ("delete that from your memory", ForgetRequest("bare")),
    ("I don't want that stored", ForgetRequest("bare")),
    ("please forget everything about me", ForgetRequest("everything")),
    ("Could you please forget that I moved to Pune?", ForgetRequest("specific", "I moved to Pune")),
    ("ok, forget my address", ForgetRequest("specific", "my address")),
    ("don't forget to add cilantro", None),
    ("I forgot my keys", None),
    # Mentioning "forget" is not asking us to forget.
    ("I forget the name of that cafe in Pune, any ideas?", None),
    ("I always forget my keys, any tips?", None),
    ("Forget the formal tone, make it funny", None),
    ("please don't forget my sister's birthday", None),
    ("help me delete a file in python", None),
    ("remove the cilantro from the recipe", None),
    ("what do you remember about me?", None),
])
def test_detect_forget(text, expected):
    assert detect_forget(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("What do you remember about me?", True),
    ("what do you know about me", True),
    ("show me my memories", True),
    ("What have you saved about me?", True),
    ("what do you know about black holes?", False),
    ("I'd like you to remember that I'm retired", False),
])
def test_is_recall(text, expected):
    assert is_recall(text) is expected


def test_keyword_match_beats_topic_match(session):
    repo = MemoryRepository(session)
    speech = repo.add("u1", MemoryCreate(category=Category.PROJECT, content="Writing the sangeet speech.",
                                         topics=["writing"]), now=NOW)
    repo.add("u1", MemoryCreate(category=Category.PROJECT, content="Writing a novel.", topics=["writing"]),
             now=NOW)
    found, ambiguous = candidates("the sangeet speech", repo.list_for_user("u1"))
    assert found == [speech] and not ambiguous


def test_saying_i_forget_something_deletes_nothing(session):
    play(session, "c19", [add("Lives in Pune.", "I moved to Pune", "location", slot="location")])
    player = Player(session, "c25")

    result = handle_user_message(session, "c25", "I forget the name of that cafe in Pune, any ideas?", player.now)

    assert result.intent is None and result.reply is None and result.forget is None
    assert contents(session, "u1") == ["Lives in Pune."]
    assert not ConversationRepository(session).list_messages("c25")[0].redacted


# --- forgetting reaches the user's other chats -------------------------------------------


def chat(session, cid, *texts, user="u1"):
    ConversationRepository(session).create(user, NOW, cid)
    session.commit()
    for text in texts:
        handle_user_message(session, cid, text, NOW)


def test_a_forget_in_one_chat_hides_the_fact_in_a_chat_still_waiting_for_extraction(session):
    chat(session, "laptop", "By the way, I'm vegetarian now.", "What can I cook tonight?")
    repo = ConversationRepository(session)
    repo.set_status(repo.get("laptop"), ConversationStatus.ENDED, ended_at=NOW)  # ended, not extracted yet
    session.commit()

    chat(session, "phone", "Forget that I'm vegetarian.")
    llm = FakeLLM.returning([add("Is vegetarian.", "I'm vegetarian now", "diet", slot="diet")])
    report = process_conversation(session, "laptop", llm)

    assert "vegetarian" not in llm.calls[0][1]  # the model never sees it
    assert [o.reason for o in report.blocked] == ["evidence not found in the user's messages"]
    assert contents(session, "u1") == []


def test_a_forget_reaches_a_chat_still_open_on_another_device(session):
    chat(session, "laptop", "I'm vegetarian now.", "Also I hate cilantro.")
    chat(session, "phone", "Forget that I'm vegetarian.")

    hidden = {m.content: m.redacted for m in ConversationRepository(session).list_messages("laptop")}
    assert hidden == {"I'm vegetarian now.": True, "Also I hate cilantro.": False}


def test_forget_everything_hides_every_chat_not_yet_extracted(session):
    chat(session, "laptop", "I'm vegetarian now.")
    chat(session, "phone", "please forget everything about me")

    assert all(m.redacted for m in ConversationRepository(session).list_messages("laptop"))


def test_a_bare_forget_only_hides_the_message_just_before_it_in_the_same_chat(session):
    chat(session, "laptop", "I'm vegetarian now.")
    chat(session, "phone", "I moved to Pune.", "forget that")

    assert not ConversationRepository(session).list_messages("laptop")[0].redacted
    assert ConversationRepository(session).list_messages("phone")[0].redacted


def test_a_forget_never_touches_another_users_chats(session):
    chat(session, "theirs", "I'm vegetarian now.", user="u2")
    chat(session, "mine", "Forget that I'm vegetarian.")

    assert not ConversationRepository(session).list_messages("theirs")[0].redacted
