"""Smoke test: the replay and eval run end to end on all 30 conversations with FakeLLM."""

import json

from app.models import Memory
from app.services.llm import FakeLLM
from scripts.eval import EXPECTATIONS, matches, run_eval
from scripts.replay import load_dataset


def test_eval_runs_on_the_whole_dataset_with_a_model_that_stores_nothing(tmp_path):
    expected = json.loads(EXPECTATIONS.read_text())
    llm = FakeLLM.returning([])

    result = run_eval(llm, llm, expected, load_dataset(), str(tmp_path / "eval.db"), verbose=False)

    checks = {c.id: c for c in result["checks"]}
    assert len(result["logs"]) == 30
    # Nothing stored: every "never saved" check passes, every "remembered" one fails.
    assert all(checks[s["id"]].passed for s in expected["never_saved"])
    assert not any(checks[s["id"]].passed for s in expected["must_have_at_end"])
    # Nothing stored means the c25 forget deletes nothing: the check fails on
    # that alone, whatever words a memory might have been stored in.
    assert not checks["c25-job-gone-at-once"].passed
    assert "deleted 0, expected at least 1" in checks["c25-job-gone-at-once"].detail
    # These don't depend on the model at all.
    assert checks["c16-skipped"].passed
    assert checks["c29-ok-anyway"].passed
    assert checks["c22-recall-from-db"].passed
    assert len(result["replay_ms"]) == sum(
        1 for row in load_dataset() for m in row["messages"] if m["role"] == "user")
    # c16 opted out, so 29 extraction calls.
    assert len(llm.calls) == 29


def test_memory_spec_matching():
    m = Memory(user_id="u2", content="Prefers distances in kilometres.", slot="units",
               category="units", sensitive="none", consent_quote=None, source_conversation_id="c26")
    assert matches(m, {"user": "u2", "pattern": "kilomet", "slot": "units"})
    assert matches(m, {"source_conversation": "c26"})
    assert not matches(m, {"user": "u1"})
    assert not matches(m, {"pattern": "mile"})
    assert not matches(m, {"pattern": "kilomet", "consent": True})
