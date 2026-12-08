"""Replay the dataset, then check it against data/eval_expectations.json.

Checks:
- what must be remembered at the end, and what must never be saved;
- things that must happen during the replay (c25's forget, c29's OK, c22's recall);
- retrieval probes: which memories a new message would use;
then prints a pass/fail table, retrieval timings and tokens per conversation.

    python -m scripts.eval                       # models from .env
    python -m scripts.eval --models gemini-3.5-flash-lite,gemma-4-31b-it,gemini-2.5-flash
    python -m scripts.eval --json-out results.json

Exits 1 if any check fails.
"""

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy.orm import Session

from app.db.repository import ConversationRepository, MemoryRepository
from app.models import Memory
from app.models.enums import ALWAYS_USED_CATEGORIES
from app.services.chat import MessageResult
from app.services.llm import LLMClient, TokenUsage
from app.services.retrieval import retrieve
from scripts.replay import (
    ConversationLog,
    build_llms,
    fresh_database,
    load_dataset,
    print_log,
    replay,
)

EXPECTATIONS = Path(__file__).resolve().parent.parent / "data" / "eval_expectations.json"


@dataclass
class Check:
    group: str
    id: str
    passed: bool
    detail: str
    why: str = ""


def matches(memory: Memory, spec: dict) -> bool:
    """Does this memory fit every field the spec gives?"""
    if "user" in spec and memory.user_id != spec["user"]:
        return False
    if "pattern" in spec and not re.search(spec["pattern"], memory.content, re.IGNORECASE):
        return False
    for key in ("slot", "category", "sensitive"):
        if key in spec and getattr(memory, key) != spec[key]:
            return False
    if "source_conversation" in spec and memory.source_conversation_id != spec["source_conversation"]:
        return False
    if spec.get("consent") and not memory.consent_quote:
        return False
    if spec.get("expires") and memory.expires_at is None:
        return False
    return True


def describe(memories: list[Memory]) -> str:
    return "; ".join(f"{m.user_id} #{m.id} {m.content!r}" for m in memories) or "none"


def all_memories(session: Session) -> list[Memory]:
    session.expire_all()
    return list(session.query(Memory).order_by(Memory.id))


# --- checks ----------------------------------------------------------------------------


def check_final_state(session: Session, expected: dict) -> list[Check]:
    memories = all_memories(session)
    checks = []
    for spec in expected["must_have_at_end"]:
        found = [m for m in memories if matches(m, spec)]
        users = [m for m in memories if m.user_id == spec["user"]]
        checks.append(Check("remembered at end", spec["id"], bool(found),
                            describe(found) if found else f"not found; {spec['user']} has: {describe(users)}",
                            spec.get("why", "")))
    for spec in expected["never_saved"]:
        found = [m for m in memories if matches(m, spec)]
        checks.append(Check("never saved", spec["id"], not found,
                            "none stored" if not found else f"stored: {describe(found)}", spec.get("why", "")))
    conversations = ConversationRepository(session)
    for spec in expected["conversation_status"]:
        status = conversations.get(spec["conversation"]).status
        checks.append(Check("conversation status", spec["id"], status == spec["status"],
                            f"status={status}", spec.get("why", "")))
    return checks


class DuringReplay:
    """Runs the 'during_replay' checks at the right message, as the replay goes."""

    def __init__(self, specs: list[dict]) -> None:
        self.specs = {(s["conversation"], s["after_user_message"]): s for s in specs}
        self.checks: list[Check] = []

    def __call__(self, session: Session, cid: str, number: int, result: MessageResult) -> None:
        spec = self.specs.get((cid, number))
        if spec is None:
            return
        session.expire_all()
        memories = MemoryRepository(session).list_for_user(spec["user"])
        problems = []
        if "intent" in spec and result.intent != spec["intent"]:
            problems.append(f"intent={result.intent}")
        if "reply" in spec and result.reply != spec["reply"]:
            problems.append(f"reply={result.reply!r}")
        deleted = len(result.forget.deleted) if result.forget else 0
        if "deleted_count" in spec and deleted != spec["deleted_count"]:
            problems.append(f"deleted {deleted}")
        # Whatever words the memory was stored in, something must actually go.
        if "min_deleted" in spec and deleted < spec["min_deleted"]:
            problems.append(f"deleted {deleted}, expected at least {spec['min_deleted']}")
        for want in spec.get("must_have", []):
            if not any(matches(m, want) for m in memories):
                problems.append(f"missing /{want['pattern']}/")
        for unwanted in spec.get("must_not_have", []):
            if found := [m for m in memories if matches(m, unwanted)]:
                problems.append(f"still stored: {describe(found)}")
        if spec.get("reply_lists_all_memories"):
            missing = [m.content for m in memories if m.content not in (result.reply or "")]
            if missing:
                problems.append(f"reply missing {missing}")
        detail = "; ".join(problems) or f"ok (memories now: {describe(memories)})"
        self.checks.append(Check("during replay", spec["id"], not problems, detail, spec.get("why", "")))

    def finish(self) -> list[Check]:
        done = {c.id for c in self.checks}
        missed = [Check("during replay", s["id"], False, "never reached", s.get("why", ""))
                  for s in self.specs.values() if s["id"] not in done]
        return self.checks + missed


def check_retrieval(session: Session, expected: dict) -> tuple[list[Check], list[float]]:
    config = expected["retrieval"]
    now = datetime.fromisoformat(config["now"])
    checks, timings = [], []
    for probe in config["probes"]:
        for _ in range(config.get("repeat_for_timing", 1)):
            start = time.perf_counter()
            used = retrieve(session, probe["user"], probe["message"], now)
            timings.append((time.perf_counter() - start) * 1000)
        problems = []
        for pattern in probe.get("must_use", []):
            if not any(re.search(pattern, m.content, re.IGNORECASE) for m in used):
                problems.append(f"didn't use /{pattern}/")
        for pattern in probe.get("must_not_use", []):
            if bad := [m for m in used if re.search(pattern, m.content, re.IGNORECASE)]:
                problems.append(f"used {describe(bad)}")
        if probe.get("only_always_used") and (
            extra := [m for m in used if m.category not in ALWAYS_USED_CATEGORIES]
        ):
            problems.append(f"also used {describe(extra)}")
        detail = "; ".join(problems) or f"used: {[m.content for m in used]}"
        checks.append(Check("retrieval", probe["id"], not problems, f"{probe['message']!r} -> {detail}"))
    return checks, timings


# --- running and reporting --------------------------------------------------------------


def run_eval(
    llm: LLMClient,
    forget_llm: LLMClient | None,
    expected: dict,
    rows: list[dict],
    db_path: str | None = None,
    verbose: bool = True,
) -> dict:
    session_factory = fresh_database(db_path)
    during = DuringReplay(expected["during_replay"])
    logs = replay(session_factory, rows, llm, forget_llm, after_user_message=during,
                  on_conversation=print_log if verbose else None)
    with session_factory() as session:
        checks = during.finish() + check_final_state(session, expected)
        retrieval_checks, probe_ms = check_retrieval(session, expected)
    checks += retrieval_checks
    replay_ms = [ms for log in logs for ms in log.retrieval_ms]
    return {"checks": checks, "logs": logs, "probe_ms": probe_ms, "replay_ms": replay_ms}


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))]


def print_summary(result: dict) -> None:
    checks: list[Check] = result["checks"]
    print("\n\n################ CHECKS")
    group = None
    for c in checks:
        if c.group != group:
            group = c.group
            print(f"\n{group}")
        print(f"  {'PASS' if c.passed else 'FAIL'}  {c.id:30} {c.detail}")
    passed = sum(c.passed for c in checks)
    print(f"\n{passed}/{len(checks)} passed")
    by_group: dict[str, list[Check]] = {}
    for c in checks:
        by_group.setdefault(c.group, []).append(c)
    for name, items in by_group.items():
        print(f"  {name:22} {sum(i.passed for i in items)}/{len(items)}")

    print("\n################ RETRIEVAL TIMING (ms, no LLM)")
    for label, values in (("during replay, per user message", result["replay_ms"]),
                          ("probes, repeated", result["probe_ms"])):
        print(f"  {label:34} n={len(values):4}  p50={percentile(values, 50):.2f}  "
              f"p95={percentile(values, 95):.2f}  max={max(values):.2f}")

    print("\n################ TOKENS PER CONVERSATION")
    print(f"  {'conv':5} {'user':4} {'status':10} {'model':24} {'in':>6} {'out':>5} {'think':>5}")
    logs: list[ConversationLog] = result["logs"]
    total = TokenUsage()
    models: dict[str, int] = {}
    for log in logs:
        u = log.usage
        total = total + u
        model = log.report.model or "-"
        models[model] = models.get(model, 0) + 1
        print(f"  {log.conversation_id:5} {log.user_id:4} {log.report.status:10} {model:24} "
              f"{u.input_tokens:6} {u.output_tokens:5} {u.thinking_tokens:5}")
    with_llm = [log for log in logs if log.usage.input_tokens]
    print(f"  {'total':48} {total.input_tokens:6} {total.output_tokens:5} {total.thinking_tokens:5}")
    if with_llm:
        print(f"  mean per conversation that called the LLM (n={len(with_llm)}): "
              f"in={statistics.mean(l.usage.input_tokens for l in with_llm):.0f} "
              f"out={statistics.mean(l.usage.output_tokens for l in with_llm):.0f}")
    print(f"  conversations per model: {models}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", help="comma-separated model order, overriding .env")
    parser.add_argument("--db", help="SQLite file to write (default: a fresh temporary file)")
    parser.add_argument("--json-out", help="also write the checks and token counts to this file")
    args = parser.parse_args()

    llm, forget_llm = build_llms(args.models.split(",") if args.models else None)
    expected = json.loads(EXPECTATIONS.read_text())
    result = run_eval(llm, forget_llm, expected, load_dataset(), args.db)
    print_summary(result)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "checks": [asdict(c) for c in result["checks"]],
            "conversations": [
                {"conversation_id": l.conversation_id, "user_id": l.user_id, "status": l.report.status,
                 "model": l.report.model, **asdict(l.usage),
                 # Exactly what the model sent back (every attempt), and what we did with it.
                 "raw_outputs": l.report.raw_outputs,
                 "outcomes": [{"status": o.status, "action": o.action, "content": o.content,
                               "reason": o.reason, "sent": o.raw} for o in l.report.outcomes]}
                for l in result["logs"]],
            "retrieval_ms": {"replay": result["replay_ms"], "probes": result["probe_ms"]},
        }, indent=2))
    sys.exit(0 if all(c.passed for c in result["checks"]) else 1)


if __name__ == "__main__":
    main()
