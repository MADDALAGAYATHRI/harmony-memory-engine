"""Pick the memories to use for a message: no LLM, one query, a few milliseconds.

- Always used: how to talk to the user (style, units, language, format,
  explanation level). These shape every reply and never feel creepy.
- Used only when relevant: memories whose topics or words match the message.
- Health memories need a food, fitness or health message, whatever topics
  extraction gave them, so a meal plan still brings up diabetes but a
  question about coworking spaces never does.
- Expired memories are never used; at most MAX_MEMORIES are returned.
"""

from datetime import datetime

from sqlalchemy.orm import Session

from app.db.repository import MemoryRepository
from app.models import Memory
from app.models.enums import ALWAYS_USED_CATEGORIES, Sensitivity, Topic
from app.services.topics import CATEGORY_TOPICS, keywords, topics_of

MAX_MEMORIES = 8
HEALTH_RELEVANT = frozenset({Topic.FOOD, Topic.FITNESS, Topic.HEALTH})


def _score(memory: Memory, message_topics: set[Topic], message_words: set[str]) -> int:
    """0 means not relevant. A shared topic counts 2, each shared word counts 1."""
    if memory.sensitive == Sensitivity.HEALTH:
        return 3 if message_topics & HEALTH_RELEVANT else 0
    memory_topics = set(memory.topics) | {CATEGORY_TOPICS.get(memory.category)}
    return 2 * len(message_topics & memory_topics) + len(message_words & keywords(memory.content))


def retrieve(session: Session, user_id: str, message: str | None, now: datetime) -> list[Memory]:
    """Memories to use for this message; with no message, only the always-used ones."""
    memories = MemoryRepository(session).list_for_user(user_id, now=now)
    always = [m for m in memories if m.category in ALWAYS_USED_CATEGORIES]
    if not message:
        return always[:MAX_MEMORIES]

    message_topics, message_words = topics_of(message), keywords(message)
    scored = [
        (score, m)
        for m in memories
        if m.category not in ALWAYS_USED_CATEGORIES
        and (score := _score(m, message_topics, message_words)) > 0
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1].id))
    return (always + [m for _, m in scored])[:MAX_MEMORIES]
