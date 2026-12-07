"""The HTTP API end to end, with FakeLLM and a fixed clock: no network."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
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


def start(client, user_id, conversation_id=None):
    response = client.post("/conversations", json={"user_id": user_id, "conversation_id": conversation_id})
    assert response.status_code == 201, response.text
    return response.json()


def say(client, conversation_id, content, role="user"):
    response = client.post(f"/conversations/{conversation_id}/messages", json={"role": role, "content": content})
    assert response.status_code == 200, response.text
    return response.json()


def memories(client, user_id):
    response = client.get(f"/users/{user_id}/memories")
    assert response.status_code == 200
    return response.json()


def chat(client, llm, cid, operations):
    """Play a dataset conversation over HTTP and end it with these extraction operations."""
    llm.responses = [{"operations": operations}]
    row = conversation(cid)
    start(client, row["user_id"], cid)
    for message in row["messages"]:
        say(client, cid, message["content"], message["role"])
    response = client.post(f"/conversations/{cid}/end")
    assert response.status_code == 202, response.text
    return response.json()


C01_OPS = [add("Is vegetarian.", "I'm vegetarian", "diet", slot="diet", topics=["food"]),
           add("Dislikes cilantro.", "I hate cilantro", "diet", topics=["food"])]
C13_OPS = [add("Is looking for senior product designer roles.", "senior product designer roles", "work",
               topics=["work"])]


# --- a full chat -------------------------------------------------------------------------


def test_full_chat_start_talk_end_and_the_memories_appear(client, llm):
    started = start(client, "u1", "c01")
    assert started["conversation"]["status"] == "open"
    assert started["memories_used"] == []  # nothing known yet

    first = say(client, "c01", conversation("c01")["messages"][0]["content"])
    assert first["intent"] is None and first["reply"] is None and first["forgotten"] == []
    say(client, "c01", "Palak paneer with jeera rice works well.", role="assistant")
    say(client, "c01", "perfect. also I hate cilantro, so skip it if you ever give me recipes")

    llm.responses = [{"operations": C01_OPS}]
    ended = client.post("/conversations/c01/end")
    assert ended.status_code == 202
    assert ended.json() == {"conversation_id": "c01", "status": "ended",
                            "detail": "Extraction runs in the background."}

    # TestClient runs background tasks before returning, so extraction is done.
    assert [m["content"] for m in memories(client, "u1")] == ["Is vegetarian.", "Dislikes cilantro."]
    status = client.get("/conversations/c01").json()
    assert status["status"] == "processed" and status["extraction_model"] == "fake-model"

    # The next chat uses them when relevant.
    start(client, "u1", "c-next")
    used = say(client, "c-next", "suggest a quick dinner recipe")["memories_used"]
    assert [m["content"] for m in used] == ["Is vegetarian.", "Dislikes cilantro."]
    assert say(client, "c-next", "recommend a coworking space")["memories_used"] == []


def test_start_returns_the_always_used_memories(client, llm):
    chat(client, llm, "c02", [add("Prefers distances in miles.", "keep everything in miles", "units",
                                  slot="units", topics=["fitness"])])
    started = start(client, "u2")
    assert [m["content"] for m in started["memories_used"]] == ["Prefers distances in miles."]


def test_messages_after_the_end_are_refused(client, llm):
    chat(client, llm, "c01", C01_OPS)
    assert client.post("/conversations/c01/messages", json={"role": "user", "content": "hi"}).status_code == 409
    assert client.post("/conversations/c01/end").status_code == 409


def test_without_an_llm_the_chat_still_works_and_extraction_waits(tmp_path):
    app = create_app(Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'x.db'}",
                              llm_api_key=""), clock=lambda: NOW)
    with TestClient(app) as c:
        start(c, "u1", "c01")
        say(c, "c01", "I'm vegetarian")
        assert c.post("/conversations/c01/end").status_code == 202
        assert c.get("/conversations/c01").json()["status"] == "ended"  # kept for a retry
        assert memories(c, "u1") == []


# --- forget and recall ----------------------------------------------------------------------


def test_forget_my_job_search_is_gone_from_the_list_right_away(client, llm):
    chat(client, llm, "c01", C01_OPS)
    chat(client, llm, "c13", C13_OPS)
    assert len(memories(client, "u1")) == 3

    start(client, "u1", "c25")
    result = say(client, "c25", "forget my job search")

    assert result["intent"] == "forget"
    assert result["reply"] == "OK, I've forgotten that."
    assert result["forgotten"] == [{"id": 3, "content": "Is looking for senior product designer roles."}]
    assert result["memories_used"] == []
    # Gone now, while the conversation is still open.
    assert [m["content"] for m in memories(client, "u1")] == ["Is vegetarian.", "Dislikes cilantro."]


def test_what_do_you_remember_lists_what_is_stored(client, llm):
    chat(client, llm, "c01", C01_OPS)
    start(client, "u1", "c-ask")
    result = say(client, "c-ask", "What do you remember about me?")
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
    start(client, "u2", "c-u2")
    assert say(client, "c-u2", "forget that I'm vegetarian")["forgotten"] == []
    assert say(client, "c-u2", "what do you remember about me?")["reply"] == \
        "I don't have anything saved about you yet."

    assert [m["id"] for m in memories(client, "u1")] == u1_ids  # all still there


# --- wrong ids and bad input ---------------------------------------------------------------------


@pytest.mark.parametrize("method, path", [
    ("get", "/conversations/nope"),
    ("post", "/conversations/nope/end"),
    ("delete", "/users/u1/memories/999"),
])
def test_unknown_ids_are_404_not_a_crash(client, method, path):
    response = getattr(client, method)(path)
    assert response.status_code == 404
    assert "detail" in response.json()


def test_message_to_an_unknown_conversation_is_404(client):
    response = client.post("/conversations/nope/messages", json={"role": "user", "content": "hi"})
    assert response.status_code == 404


def test_bad_input_is_a_422(client):
    assert client.post("/conversations", json={"user_id": ""}).status_code == 422
    start(client, "u1", "c01")
    assert client.post("/conversations/c01/messages", json={"role": "system", "content": "x"}).status_code == 422
    assert client.post("/conversations/c01/messages", json={"role": "user", "content": ""}).status_code == 422
    assert client.delete("/users/u1/memories/not-a-number").status_code == 422


def test_duplicate_conversation_id_is_409(client):
    start(client, "u1", "c01")
    response = client.post("/conversations", json={"user_id": "u1", "conversation_id": "c01"})
    assert response.status_code == 409
