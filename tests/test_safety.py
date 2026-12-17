"""Step 3 safety rules in the runner and graph: cancel, retries, the tool ledger, budget, expiry."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import plan, reflect
from langgraph.checkpoint.memory import InMemorySaver

from orchestrator.config import get_settings
from orchestrator.db import _now
from orchestrator.graph import UNKNOWN_OUTCOME, build_graph
from orchestrator.llm import ScriptedLLM
from orchestrator.runner import Orchestrator, cancel_run

EMAIL = {"to": "ops@example.com", "subject": "Report", "body": "All green."}


def _outbox() -> list[Path]:
    box = Path(get_settings().workspace_dir) / "outbox"
    return sorted(box.glob("*.eml")) if box.exists() else []


def _orchestrator(llm, registry, memory, store, *, saver=None, token_budget=0, **kw):
    graph = build_graph(
        llm=llm,
        registry=registry,
        memory=memory,
        step_log=store,
        checkpointer=saver or InMemorySaver(),
        token_budget=token_budget,
    )
    return Orchestrator(graph, store, **kw)


def _last_observation(orch: Orchestrator, run_id: str) -> dict:
    return orch.graph.get_state(orch.config(run_id)).values["observations"][-1]


class HookedLLM(ScriptedLLM):
    """Runs `hook` just before answering call number `at` (1-based)."""

    def __init__(self, at: int, hook) -> None:
        super().__init__()
        self.at, self.hook = at, hook

    def complete(self, **kwargs):
        if len(self.calls) + 1 == self.at:
            self.hook()
        return super().complete(**kwargs)


class WorkerDied(BaseException):
    """Not an Exception: like a killed worker, the runner gets no chance to record a failure."""


# -- cancel -------------------------------------------------------------------------------------


def test_cancel_while_running_stops_at_the_next_step(registry, memory, store):
    run = store.create_run("compute")
    llm = HookedLLM(at=2, hook=lambda: cancel_run(store, run.id, "bob"))
    llm.push(
        plan("compute"),
        ScriptedLLM.tool_call("calculator", {"expression": "1+1"}, "tu_1"),
        reflect("finish", answer="2"),
    )
    outcome = _orchestrator(llm, registry, memory, store).start(run.id)

    assert outcome.status == "cancelled"
    assert store.get_run(run.id).error == "cancelled by bob"
    nodes = [s.node for s in store.list_steps(run.id)]
    assert nodes == ["plan", "act", "cancel"]  # the act in flight finished; nothing after it


def test_a_resume_that_arrives_after_a_cancel_does_nothing(llm, registry, memory, store):
    llm.push(plan("email"), ScriptedLLM.tool_call("send_email", EMAIL, "tu_mail"))
    orch = _orchestrator(llm, registry, memory, store)
    run = store.create_run("email ops")
    assert orch.start(run.id).status == "awaiting_approval"

    assert cancel_run(store, run.id, "eve") == "cancelled"
    assert orch.resume(run.id, {"approved": True}).status == "cancelled"
    assert _outbox() == []
    with pytest.raises(ValueError):
        cancel_run(store, run.id)


# -- retries ------------------------------------------------------------------------------------


def test_a_redelivered_start_continues_from_the_checkpoint(registry, memory, store):
    def die():
        raise WorkerDied

    saver = InMemorySaver()  # stands in for Redis, which outlives the worker
    run = store.create_run("compute")
    first = HookedLLM(at=2, hook=die).push(plan("compute"))
    with pytest.raises(WorkerDied):
        _orchestrator(first, registry, memory, store, saver=saver).start(run.id)
    assert store.get_run(run.id).status == "running"  # left behind by the dead worker

    second = ScriptedLLM().push(
        ScriptedLLM.tool_call("calculator", {"expression": "2+2"}, "tu_1"),
        reflect("finish", answer="4"),
    )
    outcome = _orchestrator(second, registry, memory, store, saver=saver).start(run.id)
    assert outcome.status == "completed" and outcome.final_answer == "4"
    assert [c["schema"] for c in second.calls] == [None, "Reflection"]  # the plan was not redone


def test_a_stale_decision_is_not_applied_to_the_next_approval(llm, registry, memory, store):
    second = EMAIL | {"to": "cfo@example.com"}
    llm.push(plan("email twice"), ScriptedLLM.tool_call("send_email", EMAIL, "tu_a"))
    orch = _orchestrator(llm, registry, memory, store)
    run = store.create_run("email ops, then the cfo")
    orch.start(run.id)

    first_decision = {"approved": True, "reviewer": "eve", "tool_use_id": "tu_a"}
    llm.push(
        reflect("continue", complete=False),
        ScriptedLLM.tool_call("send_email", second, "tu_b"),
    )
    assert orch.resume(run.id, first_decision).status == "awaiting_approval"  # now for tu_b
    assert len(_outbox()) == 1

    # The task for the first decision is delivered again (its worker died before the ack).
    outcome = orch.resume(run.id, first_decision)
    assert outcome.status == "awaiting_approval"
    assert outcome.pending_approval["tool_use_id"] == "tu_b"
    assert len(_outbox()) == 1  # the cfo email still waits for its own decision
    assert [a.tool_use_id for a in store.list_approvals(run.id)] == ["tu_a"]


def test_resume_without_a_pause_is_refused(llm, make_orchestrator, store):
    run = store.create_run("x")
    with pytest.raises(ValueError):
        make_orchestrator().resume(run.id, {"approved": True})
    assert store.get_run(run.id).status == "queued"  # untouched


# -- the tool ledger ----------------------------------------------------------------------------


def _paused_email_run(llm, registry, memory, store):
    llm.push(plan("email"), ScriptedLLM.tool_call("send_email", EMAIL, "tu_mail"))
    orch = _orchestrator(llm, registry, memory, store)
    run = store.create_run("email ops")
    assert orch.start(run.id).status == "awaiting_approval"
    llm.push(reflect("finish", answer="done"))
    return orch, run


def test_an_approved_tool_that_already_ran_is_not_run_again(llm, registry, memory, store):
    orch, run = _paused_email_run(llm, registry, memory, store)
    store.begin_tool_execution(run.id, "tu_mail", "send_email")
    store.finish_tool_execution(run.id, "tu_mail", {"ok": True, "content": "sent earlier"})

    assert orch.resume(run.id, {"approved": True}).status == "completed"
    assert _outbox() == []
    assert _last_observation(orch, run.id)["content"] == "sent earlier"


def test_an_approved_tool_with_an_unknown_outcome_is_not_retried(llm, registry, memory, store):
    orch, run = _paused_email_run(llm, registry, memory, store)
    store.begin_tool_execution(run.id, "tu_mail", "send_email")  # claimed, never finished

    assert orch.resume(run.id, {"approved": True}).status == "completed"
    assert _outbox() == []
    observation = _last_observation(orch, run.id)
    assert observation["ok"] is False and observation["content"] == UNKNOWN_OUTCOME


def test_the_ledger_records_an_approved_tool_run(llm, registry, memory, store):
    orch, run = _paused_email_run(llm, registry, memory, store)
    orch.resume(run.id, {"approved": True})
    assert len(_outbox()) == 1
    status, result = store.begin_tool_execution(run.id, "tu_mail", "send_email")
    assert status == "done" and result["ok"] is True


# -- token usage and the budget -----------------------------------------------------------------


def test_usage_is_recorded_per_model_and_the_budget_stops_the_run(registry, memory, store):
    llm = ScriptedLLM().push(
        replace(
            plan("a", "b"),
            model="claude-opus-5-5",
            usage={"input_tokens": 40, "output_tokens": 10, "cache_read_input_tokens": 20},
        ),
        replace(
            ScriptedLLM.tool_call("calculator", {"expression": "1+1"}, "tu_1"),
            model="claude-sonnet-5-5",
            usage={"input_tokens": 30, "output_tokens": 5},
        ),
        reflect("finish", answer="never reached"),
    )
    run = store.create_run("compute")
    outcome = _orchestrator(llm, registry, memory, store, token_budget=85).start(run.id)

    # The budget counts the 20 cache reads as 2: 40 + 10 + 2 + 30 + 5 = 87.
    assert outcome.status == "budget_exceeded"
    assert "87 of 85" in outcome.error
    saved = store.get_run(run.id)
    assert saved.tokens_used == 105  # what is reported stays the raw total
    assert saved.usage["claude-opus-5-5"]["cache_read_input_tokens"] == 20
    assert saved.usage["claude-sonnet-5-5"]["input_tokens"] == 30
    assert len(llm.calls) == 2  # the reflect call was refused before it was sent


def test_cache_reads_count_as_a_tenth_of_the_budget(registry, memory, store):
    llm = ScriptedLLM().push(
        replace(plan("a"), usage={"input_tokens": 10, "cache_read_input_tokens": 500}),
        ScriptedLLM.say("done"),
        reflect("finish", answer="2"),
    )
    run = store.create_run("compute")
    # 510 tokens in all, but only 60 against the budget: the run is not stopped.
    outcome = _orchestrator(llm, registry, memory, store, token_budget=100).start(run.id)

    assert outcome.status == "completed"
    assert store.get_run(run.id).tokens_used == 510
    assert store.budget_used(run.id) == 60


# -- approval expiry ----------------------------------------------------------------------------


def test_an_approval_that_expires_cannot_be_resumed(llm, registry, memory, store):
    llm.push(plan("email"), ScriptedLLM.tool_call("send_email", EMAIL, "tu_mail"))
    orch = _orchestrator(llm, registry, memory, store, approval_ttl_seconds=60)
    run = store.create_run("email ops")
    orch.start(run.id)
    assert store.get_run(run.id).approval_expires_at is not None

    assert store.expire_overdue(_now() + timedelta(seconds=30)) == 0
    assert store.expire_overdue(_now() + timedelta(seconds=61)) == 1
    assert store.get_run(run.id).status == "expired"
    assert orch.resume(run.id, {"approved": True}).status == "expired"
    assert _outbox() == []


# -- task time limits and runs whose task is gone ---------------------------------------------


def test_the_soft_time_limit_fails_the_run(registry, memory, store):
    from billiard.exceptions import SoftTimeLimitExceeded

    def time_up():
        raise SoftTimeLimitExceeded()

    llm = HookedLLM(at=1, hook=time_up).push(plan("a"), ScriptedLLM.say("never reached"))
    run = store.create_run("slow")
    outcome = _orchestrator(llm, registry, memory, store).start(run.id)

    assert outcome.status == "failed"
    assert "SoftTimeLimitExceeded" in outcome.error


def test_runs_whose_task_stopped_are_settled(store):
    stuck = store.create_run("killed mid-run")
    stopping = store.create_run("cancel asked, then killed")
    busy = store.create_run("still going")
    moves = ((stuck.id, "running"), (stopping.id, "cancelling"), (busy.id, "running"))
    for run_id, status in moves:
        assert store.transition(run_id, {"queued"}, status=status)

    later = _now() + timedelta(seconds=600)
    with store.Session.begin() as s:  # `busy` was updated a moment before the check
        s.get(type(stuck), busy.id).updated_at = later - timedelta(seconds=30)

    assert store.fail_abandoned(quiet_seconds=300, now=later) == 2
    assert store.get_run(stuck.id).status == "failed"
    assert "replay continues it" in store.get_run(stuck.id).error
    assert store.get_run(stopping.id).status == "cancelled"
    assert store.get_run(busy.id).status == "running"
    assert store.fail_abandoned(quiet_seconds=300, now=later) == 0
