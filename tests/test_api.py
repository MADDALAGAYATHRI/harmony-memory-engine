"""The HTTP API end to end, with FakeLLM and a fixed clock: no network."""

import re
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.db.repository import ConversationRepository
from app.db.session import init_db, make_engine, make_session_factory
from app.main import create_app
from app.models.enums import ConversationStatus, Role
from app.services.llm import FakeLLM
from tests.dataset import add, conversation

IST = timezone(timedelta(hours=5, minutes=30))
NOW = datetime(2026, 10, 18, 10, 30, tzinfo=IST)


def make_client(tmp_path, llm) -> TestClient:
    app = create_app(Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'api.db'}"),
                     llm=llm, clock=lambda: NOW)
    return TestClient(app)


@pytest.fixture
def llm():
    return FakeLLM.returning([])


@pytest.fixture
def client(tmp_path, llm):
    with make_client(tmp_path, llm) as c:  # runs startup and shutdown
        yield c


def start(client, user_id) -> str:
    """Start a chat; returns the id the server made for it."""
    response = client.post("/conversations", json={"user_id": user_id})
    assert response.status_code == 201, response.text
    return response.json()["conversation"]["id"]


def say(client, user_id, cid, content, role="user"):
    response = client.post(f"/conversations/{cid}/messages", params={"user_id": user_id},
                           json={"role": role, "content": content})
    assert response.status_code == 200, response.text
    return response.json()


def end(client, user_id, cid):
    return client.post(f"/conversations/{cid}/end", params={"user_id": user_id})


def memories(client, user_id):
    response = client.get(f"/users/{user_id}/memories")
    assert response.status_code == 200
    return response.json()


def chat(client, llm, dataset_cid, operations) -> str:
    """Play a dataset conversation over HTTP and end it with these extraction operations."""
    llm.responses = [{"operations": operations}]
    row = conversation(dataset_cid)
    user = row["user_id"]
    cid = start(client, user)
    for message in row["messages"]:
        say(client, user, cid, message["content"], message["role"])
    response = end(client, user, cid)
    assert response.status_code == 202, response.text
    return cid


C01_OPS = [add("Is vegetarian.", "I'm vegetarian", "diet", slot="diet", topics=["food"]),
           add("Dislikes cilantro.", "I hate cilantro", "diet", topics=["food"])]
C13_OPS = [add("Is looking for senior product designer roles.", "senior product designer roles", "work",
               topics=["work"])]


# --- a full chat -------------------------------------------------------------------------


def test_full_chat_start_talk_end_and_the_memories_appear(client, llm):
    response = client.post("/conversations", json={"user_id": "u1"})
    started = response.json()
    cid = started["conversation"]["id"]
    assert started["conversation"]["status"] == "open"
    assert started["memories_used"] == []  # nothing known yet

    first = say(client, "u1", cid, conversation("c01")["messages"][0]["content"])
    assert first["intent"] is None and first["reply"] is None and first["forgotten"] == []
    say(client, "u1", cid, "Palak paneer with jeera rice works well.", role="assistant")
    say(client, "u1", cid, "perfect. also I hate cilantro, so skip it if you ever give me recipes")

    llm.responses = [{"operations": C01_OPS}]
    ended = end(client, "u1", cid)
    assert ended.status_code == 202
    assert ended.json() == {"conversation_id": cid, "status": "ended",
                            "detail": "Extraction runs in the background."}

    # TestClient runs background tasks before returning, so extraction is done.
    assert [m["content"] for m in memories(client, "u1")] == ["Is vegetarian.", "Dislikes cilantro."]
    status = client.get(f"/conversations/{cid}", params={"user_id": "u1"}).json()
    assert status["status"] == "processed" and status["extraction_model"] == "fake-model"

    # The next chat uses them when relevant.
    nxt = start(client, "u1")
    used = say(client, "u1", nxt, "suggest a quick dinner recipe")["memories_used"]
    assert [m["content"] for m in used] == ["Is vegetarian.", "Dislikes cilantro."]
    assert say(client, "u1", nxt, "recommend a coworking space")["memories_used"] == []


def test_start_returns_the_always_used_memories(client, llm):
    chat(client, llm, "c02", [add("Prefers distances in miles.", "keep everything in miles", "units",
                                  slot="units", topics=["fitness"])])
    started = client.post("/conversations", json={"user_id": "u2"}).json()
    assert [m["content"] for m in started["memories_used"]] == ["Prefers distances in miles."]


def test_messages_after_the_end_are_refused(client, llm):
    cid = chat(client, llm, "c01", C01_OPS)
    response = client.post(f"/conversations/{cid}/messages", params={"user_id": "u1"},
                           json={"role": "user", "content": "hi"})
    assert response.status_code == 409
    assert end(client, "u1", cid).status_code == 409


def test_without_an_llm_the_chat_still_works_and_extraction_waits(tmp_path):
    app = create_app(Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'x.db'}",
                              llm_api_key=""), clock=lambda: NOW)
    with TestClient(app) as c:
        cid = start(c, "u1")
        say(c, "u1", cid, "I'm vegetarian")
        assert end(c, "u1", cid).status_code == 202
        assert c.get(f"/conversations/{cid}", params={"user_id": "u1"}).json()["status"] == "ended"
        assert memories(c, "u1") == []


# --- forget and recall ----------------------------------------------------------------------


def test_forget_my_job_search_is_gone_from_the_list_right_away(client, llm):
    chat(client, llm, "c01", C01_OPS)
    chat(client, llm, "c13", C13_OPS)
    assert len(memories(client, "u1")) == 3

    cid = start(client, "u1")
    result = say(client, "u1", cid, "forget my job search")

    assert result["intent"] == "forget"
    assert result["reply"] == "OK, I've forgotten that."
    assert result["forgotten"] == [{"id": 3, "content": "Is looking for senior product designer roles."}]
    assert result["memories_used"] == []
    # Gone now, while the conversation is still open.
    assert [m["content"] for m in memories(client, "u1")] == ["Is vegetarian.", "Dislikes cilantro."]


def test_what_do_you_remember_lists_what_is_stored(client, llm):
    chat(client, llm, "c01", C01_OPS)
    cid = start(client, "u1")
    result = say(client, "u1", cid, "What do you remember about me?")
    assert result["intent"] == "recall"
    assert result["reply"].splitlines()[1:3] == ["- Is vegetarian.", "- Dislikes cilantro."]


# --- deleting from the list -------------------------------------------------------------------


def test_delete_one_memory(client, llm):
    chat(client, llm, "c01", C01_OPS)
    veg_id = memories(client, "u1")[0]["id"]

    assert client.delete(f"/users/u1/memories/{veg_id}").status_code == 204
    assert [m["content"] for m in memories(client, "u1")] == ["Dislikes cilantro."]
    assert client.delete(f"/users/u1/memories/{veg_id}").status_code == 404  # already gone


def test_delete_all_memories(client, llm):
    chat(client, llm, "c01", C01_OPS)
    response = client.delete("/users/u1/memories")
    assert response.status_code == 200 and response.json() == {"deleted": 2}
    assert memories(client, "u1") == []
    assert client.delete("/users/u1/memories").json() == {"deleted": 0}


# --- one user can't see or touch another's memories --------------------------------------------


def test_users_cannot_see_or_delete_each_others_memories(client, llm):
    chat(client, llm, "c01", C01_OPS)  # u1
    u1_ids = [m["id"] for m in memories(client, "u1")]

    assert memories(client, "u2") == []  # u2 sees nothing of u1's
    for memory_id in u1_ids:
        assert client.delete(f"/users/u2/memories/{memory_id}").status_code == 404
    assert client.delete("/users/u2/memories").json() == {"deleted": 0}
    cid = start(client, "u2")
    assert say(client, "u2", cid, "forget that I'm vegetarian")["forgotten"] == []
    assert say(client, "u2", cid, "what do you remember about me?")["reply"] == \
        "I don't have anything saved about you yet."

    assert [m["id"] for m in memories(client, "u1")] == u1_ids  # all still there


def test_a_conversation_id_alone_gives_no_access_to_its_user(client, llm):
    chat(client, llm, "c01", C01_OPS)  # u1 now has memories
    cid = start(client, "u1")
    message = {"role": "user", "content": "what do you remember about me?"}

    # Someone holding u1's conversation id, but not as u1: the same 404 as a missing chat.
    for user in ("u2", "U1", "u1 "):
        assert client.get(f"/conversations/{cid}", params={"user_id": user}).status_code == 404
        assert client.post(f"/conversations/{cid}/messages", params={"user_id": user},
                           json=message).status_code == 404
        assert end(client, user, cid).status_code == 404
    # No user at all is refused before anything is looked up.
    assert client.get(f"/conversations/{cid}").status_code == 422
    assert client.post(f"/conversations/{cid}/messages", json=message).status_code == 422

    # Nothing happened to u1's chat or memories.
    status = client.get(f"/conversations/{cid}", params={"user_id": "u1"}).json()
    assert status["status"] == "open"
    assert len(memories(client, "u1")) == 2


def test_the_server_makes_the_conversation_id_and_a_caller_cannot_choose_one(client):
    response = client.post("/conversations", json={"user_id": "u1", "conversation_id": "c01"})
    assert response.status_code == 422  # unknown field, refused rather than ignored

    ids = {start(client, "u1") for _ in range(3)}
    assert len(ids) == 3
    assert all(re.fullmatch(r"[0-9a-f]{32}", cid) for cid in ids)  # random, not guessable


# --- timestamps are real times on the live server ------------------------------------------------


class TickingClock:
    """Every reading is a minute later than the last, like a real clock between requests."""

    def __init__(self, start):
        self.now = start

    def __call__(self):
        self.now += timedelta(minutes=1)
        return self.now


def conversation_status(client, user_id, cid):
    status = client.get(f"/conversations/{cid}", params={"user_id": user_id}).json()
    return {k: datetime.fromisoformat(v) if k.endswith("_at") and v else v for k, v in status.items()}


def times(memory):
    return {k: datetime.fromisoformat(memory[k]) for k in ("created_at", "updated_at")}


def test_end_time_and_memory_times_are_when_things_happened_not_when_the_chat_started(tmp_path, llm):
    clock = TickingClock(NOW)
    app = create_app(Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'api.db'}"),
                     llm=llm, clock=clock)
    with TestClient(app) as c:
        # Chat 1: says where they live; extraction adds the memory.
        first = start(c, "u1")
        say(c, "u1", first, "I live in Pune")
        llm.responses = [{"operations": [add("Lives in Pune.", "I live in Pune", "location", slot="location")]}]
        assert end(c, "u1", first).status_code == 202  # TestClient runs the extraction right away

        chat1 = conversation_status(c, "u1", first)
        assert chat1["status"] == "processed"
        assert chat1["ended_at"] > chat1["started_at"]  # /end's own time, not overwritten by extraction
        [pune] = memories(c, "u1")
        added = times(pune)
        assert added["created_at"] == added["updated_at"] > chat1["ended_at"]  # written after the end

        # Chat 2: they moved; the memory is updated.
        second = start(c, "u1")
        say(c, "u1", second, "I moved to Bangalore")
        llm.responses = [{"operations": [add("Lives in Bangalore.", "I moved to Bangalore", "location",
                                             slot="location")]}]
        end(c, "u1", second)

        chat2 = conversation_status(c, "u1", second)
        assert chat2["ended_at"] > chat2["started_at"]
        [bangalore] = memories(c, "u1")
        assert bangalore["id"] == pune["id"] and bangalore["content"] == "Lives in Bangalore."
        updated = times(bangalore)
        assert updated["created_at"] == added["created_at"]  # first learned in chat 1
        assert updated["updated_at"] > chat2["ended_at"] > chat2["started_at"]  # not the chat's start


# --- restarts ----------------------------------------------------------------------------------


def test_memories_survive_a_restart(tmp_path, llm):
    with make_client(tmp_path, llm) as c:
        chat(c, llm, "c01", C01_OPS)
    with make_client(tmp_path, FakeLLM.returning([])) as c:  # a new process on the same file
        assert [m["content"] for m in memories(c, "u1")] == ["Is vegetarian.", "Dislikes cilantro."]


def test_a_chat_stuck_in_processing_is_released_when_the_server_starts(tmp_path, llm):
    # The server stopped while extracting this chat: claimed, never finished.
    engine = make_engine(f"sqlite:///{tmp_path / 'api.db'}")
    init_db(engine)
    with make_session_factory(engine)() as session:
        repo = ConversationRepository(session)
        repo.create("u1", NOW, "stuck")
        repo.add_message("stuck", Role.USER, "I'm vegetarian", now=NOW)
        repo.set_status(repo.get("stuck"), ConversationStatus.ENDED, ended_at=NOW)
        session.commit()
        assert repo.claim_for_extraction("stuck")
    engine.dispose()

    with make_client(tmp_path, llm) as c:
        status = c.get("/conversations/stuck", params={"user_id": "u1"}).json()
        assert status["status"] == "ended"  # claim released; transcript kept for a later run


def test_a_failed_extraction_can_be_retried_by_its_user_only(client, llm):
    cid = start(client, "u1")
    say(client, "u1", cid, "I'm vegetarian")
    llm.responses = ["broken", "still broken"]  # unusable twice: the run fails, the transcript is kept
    assert end(client, "u1", cid).status_code == 202
    status = lambda: client.get(f"/conversations/{cid}", params={"user_id": "u1"}).json()["status"]
    assert status() == "ended" and memories(client, "u1") == []

    retry = lambda user: client.post(f"/conversations/{cid}/retry", params={"user_id": user})
    assert retry("u2").status_code == 404  # not their conversation
    assert status() == "ended"

    llm.responses = [{"operations": [add("Is vegetarian.", "I'm vegetarian", "diet", slot="diet")]}]
    response = retry("u1")
    assert response.status_code == 202
    assert response.json()["conversation_id"] == cid
    assert status() == "processed"
    assert [m["content"] for m in memories(client, "u1")] == ["Is vegetarian."]

    # Done once: a processed chat can't be retried, so nothing is stored twice.
    assert retry("u1").status_code == 409
    assert len(memories(client, "u1")) == 1


def test_only_an_ended_unprocessed_chat_can_be_retried(client, llm):
    still_open = start(client, "u1")
    assert client.post(f"/conversations/{still_open}/retry", params={"user_id": "u1"}).status_code == 409
    assert client.post("/conversations/nope/retry", params={"user_id": "u1"}).status_code == 404

    opted_out = start(client, "u1")
    say(client, "u1", opted_out, "please don't save anything from this chat")
    end(client, "u1", opted_out)
    assert client.get(f"/conversations/{opted_out}", params={"user_id": "u1"}).json()["status"] == "skipped"
    assert client.post(f"/conversations/{opted_out}/retry", params={"user_id": "u1"}).status_code == 409


# --- wrong ids and bad input ---------------------------------------------------------------------


@pytest.mark.parametrize("method, path", [
    ("get", "/conversations/nope?user_id=u1"),
    ("post", "/conversations/nope/end?user_id=u1"),
    ("delete", "/users/u1/memories/999"),
])
def test_unknown_ids_are_404_not_a_crash(client, method, path):
    response = getattr(client, method)(path)
    assert response.status_code == 404
    assert "detail" in response.json()


def test_message_to_an_unknown_conversation_is_404(client):
    response = client.post("/conversations/nope/messages", params={"user_id": "u1"},
                           json={"role": "user", "content": "hi"})
    assert response.status_code == 404


def test_bad_input_is_a_422(client):
    assert client.post("/conversations", json={"user_id": ""}).status_code == 422
    cid = start(client, "u1")
    url = f"/conversations/{cid}/messages"
    assert client.post(url, params={"user_id": "u1"}, json={"role": "system", "content": "x"}).status_code == 422
    assert client.post(url, params={"user_id": "u1"}, json={"role": "user", "content": ""}).status_code == 422
    assert client.delete("/users/u1/memories/not-a-number").status_code == 422
