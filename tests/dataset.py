"""Test helpers that play conversations from data/conversations.jsonl."""

import json
from datetime import datetime
from functools import cache
from pathlib import Path

from app.db.repository import ConversationRepository
from app.models.enums import Role
from app.services.chat import MessageResult, handle_user_message
from app.services.extraction import ExtractionReport, process_conversation
from app.services.llm import FakeLLM, LLMClient

DATASET = Path(__file__).resolve().parent.parent / "data" / "conversations.jsonl"


@cache
def conversations() -> dict[str, dict]:
    with DATASET.open() as f:
        return {row["conversation_id"]: row for row in map(json.loads, f)}


def conversation(cid: str) -> dict:
    return conversations()[cid]


class Player:
    """Plays one dataset conversation message by message, through the real services."""

    def __init__(self, session, cid: str, llm: LLMClient | None = None) -> None:
        self.session, self.cid, self.llm = session, cid, llm
        self.row = conversation(cid)
        self.user_id = self.row["user_id"]
        self.now = datetime.fromisoformat(self.row["started_at"])
        self.position = 0
        ConversationRepository(session).create(self.user_id, self.now, cid)
        session.commit()

    def step(self) -> MessageResult | None:
        """Send the next message; returns the memory layer's result for user messages."""
        message = self.row["messages"][self.position]
        self.position += 1
        if message["role"] == Role.USER:
            return handle_user_message(self.session, self.cid, message["content"], self.now, self.llm)
        ConversationRepository(self.session).add_message(
            self.cid, Role.ASSISTANT, message["content"], now=self.now)
        self.session.commit()
        return None

    def play_all(self) -> list[MessageResult]:
        results = []
        while self.position < len(self.row["messages"]):
            if (result := self.step()) is not None:
                results.append(result)
        return results

    def end(self, operations: list[dict] | None = None) -> ExtractionReport:
        return process_conversation(
            self.session, self.cid, FakeLLM.returning(operations or []), now=self.now)


def play(session, cid: str, operations: list[dict] | None = None, llm=None):
    """Play a whole conversation, then run extraction with these scripted operations."""
    player = Player(session, cid, llm)
    results = player.play_all()
    return results, player.end(operations)


def add(content, evidence, category, **extra):
    return {"op": "add", "category": category, "content": content, "evidence": evidence,
            "subject": "user", "sensitive": "none", **extra}
