"""Replay data/conversations.jsonl in order, message by message, on a fresh database.

Each conversation goes through the same services as the API:
user messages through handle_user_message (so forgets happen when they're
said) and retrieval, assistant messages stored as-is, then extraction. "now"
is the conversation's started_at, never the real clock, so a replay gives
the same timing-dependent results on any day.

After each conversation it prints what changed for that user and which model
answered.

    python -m scripts.replay                       # models from .env
    python -m scripts.replay --models gemini-3.5-flash-lite,gemma-4-31b-it
"""

import argparse
import json
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.db.repository import ConversationRepository, MemoryRepository
from app.db.session import init_db, make_engine, make_session_factory
from app.models.enums import Role
from app.services.chat import MessageResult, handle_user_message
from app.services.extraction import ExtractionReport, process_conversation
from app.services.llm import GeminiClient, LLMClient, TokenUsage, get_forget_llm, get_llm
from app.services.retrieval import retrieve

DATASET = Path(__file__).resolve().parent.parent / "data" / "conversations.jsonl"

# Called after each user message: (session, conversation id, user-message number from 1, result)
AfterUserMessage = Callable[[Session, str, int, MessageResult], None]


@dataclass
class ConversationLog:
    conversation_id: str
    user_id: str
    report: ExtractionReport
    added: list[tuple[int, str]] = field(default_factory=list)
    updated: list[tuple[int, str, str]] = field(default_factory=list)  # (id, old, new)
    deleted: list[tuple[int, str]] = field(default_factory=list)
    forgets: list[MessageResult] = field(default_factory=list)
    recalls: list[MessageResult] = field(default_factory=list)
    retrieval_ms: list[float] = field(default_factory=list)
    forget_usage: TokenUsage = field(default_factory=TokenUsage)

    @property
    def usage(self) -> TokenUsage:
        return self.report.usage + self.forget_usage


def load_dataset(path: Path = DATASET) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def fresh_database(path: str | None = None) -> sessionmaker[Session]:
    if path and Path(path).exists():
        raise SystemExit(f"{path} already exists; the replay needs a fresh database")
    path = path or str(Path(tempfile.mkdtemp()) / "replay.db")
    engine = make_engine(f"sqlite:///{path}")
    init_db(engine)
    return make_session_factory(engine)


def _snapshot(session: Session, user_id: str) -> dict[int, str]:
    session.expire_all()
    return {m.id: m.content for m in MemoryRepository(session).list_for_user(user_id)}


def replay_conversation(
    session: Session,
    row: dict,
    llm: LLMClient,
    forget_llm: LLMClient | None,
    after_user_message: AfterUserMessage | None = None,
) -> ConversationLog:
    cid, user_id = row["conversation_id"], row["user_id"]
    now = datetime.fromisoformat(row["started_at"])
    before = _snapshot(session, user_id)

    conversations = ConversationRepository(session)
    conversations.create(user_id, now, cid)
    session.commit()
    forgets, recalls, timings, forget_usage = [], [], [], TokenUsage()
    user_number = 0
    for message in row["messages"]:
        if message["role"] != Role.USER:
            conversations.add_message(cid, Role.ASSISTANT, message["content"], now=now)
            session.commit()
            continue
        user_number += 1
        result = handle_user_message(session, cid, message["content"], now, forget_llm)
        start = time.perf_counter()
        retrieve(session, user_id, message["content"], now)  # as the API does for each message
        timings.append((time.perf_counter() - start) * 1000)
        if result.intent == "forget":
            forgets.append(result)
            forget_usage = forget_usage + result.forget.usage
        elif result.intent == "recall":
            recalls.append(result)
        if after_user_message:
            after_user_message(session, cid, user_number, result)

    report = process_conversation(session, cid, llm, now=now)
    after = _snapshot(session, user_id)
    return ConversationLog(
        conversation_id=cid,
        user_id=user_id,
        report=report,
        added=[(i, c) for i, c in after.items() if i not in before],
        updated=[(i, before[i], c) for i, c in after.items() if i in before and before[i] != c],
        deleted=[(i, c) for i, c in before.items() if i not in after],
        forgets=forgets,
        recalls=recalls,
        retrieval_ms=timings,
        forget_usage=forget_usage,
    )


def replay(
    session_factory: sessionmaker[Session],
    rows: list[dict],
    llm: LLMClient,
    forget_llm: LLMClient | None = None,
    after_user_message: AfterUserMessage | None = None,
    on_conversation: Callable[[ConversationLog], None] | None = None,
) -> list[ConversationLog]:
    logs = []
    with session_factory() as session:
        for row in rows:
            log = replay_conversation(session, row, llm, forget_llm, after_user_message)
            logs.append(log)
            if on_conversation:
                on_conversation(log)
    return logs


def print_log(log: ConversationLog) -> None:
    r = log.report
    head = f"\n=== {log.conversation_id} ({log.user_id}) {r.status}"
    if r.model:
        head += f" by {r.model}"
    head += f"  tokens in={log.usage.input_tokens} out={log.usage.output_tokens}"
    if len(r.raw_outputs) > 1:
        head += f"  json attempts={len(r.raw_outputs)}"
    print(head)
    if r.detail:
        print(f"   note: {r.detail}")
    for result in log.forgets:
        f = result.forget
        what = ", ".join(f"#{i} {c!r}" for i, c in f.deleted) or "nothing stored, said OK"
        extra = " (LLM chose)" if f.used_llm and not f.llm_chose_none else ""
        extra += " (LLM chose none: deleted every candidate)" if f.llm_chose_none else ""
        extra += f" (LLM failed: {f.llm_error[:80]})" if f.llm_error else ""
        print(f"   forget [{f.request.kind}] -> deleted {what}{extra}; hid {len(f.redacted_message_ids)} message(s)")
    for result in log.recalls:
        print("   recall -> " + result.reply.replace("\n", " | "))
    for i, c in log.added:
        print(f"   + #{i} {c}")
    for i, old, new in log.updated:
        print(f"   ~ #{i} {old}  ->  {new}")
    for i, c in log.deleted:
        print(f"   - #{i} {c}")
    for o in r.blocked:
        print(f"   x blocked {o.content or o.raw.get('content')!r}: {o.reason}")
    if not (log.added or log.updated or log.deleted or r.blocked or log.forgets or log.recalls):
        print("   (no change)")


def build_llms(models: list[str] | None) -> tuple[LLMClient, LLMClient]:
    """Extraction and forget clients from .env, or from an explicit model list."""
    settings = get_settings()
    if not models:
        return get_llm(settings), get_forget_llm(settings)
    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else ""
    return (
        GeminiClient(models, key, timeout=settings.llm_timeout_seconds),
        GeminiClient(models[:1], key, timeout=settings.forget_llm_timeout_seconds, attempts_per_model=1),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", help="comma-separated model order, overriding .env")
    parser.add_argument("--db", help="SQLite file to write (default: a fresh temporary file)")
    args = parser.parse_args()
    llm, forget_llm = build_llms(args.models.split(",") if args.models else None)
    replay(fresh_database(args.db), load_dataset(), llm, forget_llm, on_conversation=print_log)


if __name__ == "__main__":
    main()
