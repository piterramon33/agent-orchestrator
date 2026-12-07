from pathlib import Path

from conftest import plan, reflect

from orchestrator.config import get_settings
from orchestrator.llm import ScriptedLLM

EMAIL = {"to": "ops@example.com", "subject": "Report", "body": "All green."}


def _outbox() -> list[Path]:
    box = Path(get_settings().workspace_dir) / "outbox"
    return sorted(box.glob("*.eml")) if box.exists() else []


def _start_email_run(llm, make_orchestrator, store):
    llm.push(plan("email the report"), ScriptedLLM.tool_call("send_email", EMAIL, "tu_mail"))
    orch = make_orchestrator()
    run = store.create_run("email ops the report")
    return orch, run, orch.start(run.id)


def test_high_risk_tool_pauses_before_running(llm, make_orchestrator, store):
    _orch, run, outcome = _start_email_run(llm, make_orchestrator, store)
    assert outcome.status == "awaiting_approval"
    assert outcome.pending_approval["tool"] == "send_email"
    assert outcome.pending_approval["input"] == EMAIL
    assert store.get_run(run.id).status == "awaiting_approval"
    assert _outbox() == []  # nothing ran yet
    assert store.list_steps(run.id)[-1].status == "interrupted"


def test_approve_resumes_and_runs_tool(llm, make_orchestrator, store):
    orch, run, _ = _start_email_run(llm, make_orchestrator, store)
    llm.push(reflect("finish", answer="sent"))
    outcome = orch.resume(run.id, {"approved": True, "reviewer": "alice"})
    assert outcome.status == "completed"
    assert len(_outbox()) == 1
    approvals = store.list_approvals(run.id)
    assert approvals[0].approved and approvals[0].reviewer == "alice"
    assert [s.node for s in store.list_steps(run.id)][-3:] == ["approve", "execute", "reflect"]


def test_reject_returns_error_result_to_claude(llm, make_orchestrator, store):
    orch, run, _ = _start_email_run(llm, make_orchestrator, store)
    llm.push(
        reflect("continue", complete=False),
        ScriptedLLM.say("Understood, not sending."),
        reflect("finish", answer="not sent"),
    )
    outcome = orch.resume(run.id, {"approved": False, "comment": "wrong recipient"})
    assert outcome.status == "completed"
    assert _outbox() == []
    act_after = [c for c in llm.calls if c["tools"]][-1]
    tool_result = act_after["messages"][2]["content"][0]
    assert tool_result["is_error"] is True
    assert "wrong recipient" in tool_result["content"]


def test_reviewer_can_edit_arguments(llm, make_orchestrator, store):
    orch, run, _ = _start_email_run(llm, make_orchestrator, store)
    llm.push(reflect("finish", answer="sent"))
    edited = EMAIL | {"to": "team@example.com"}
    orch.resume(run.id, {"approved": True, "edited_input": edited})
    assert "To: team@example.com" in _outbox()[0].read_text()


def test_resume_requires_pending_approval(llm, make_orchestrator, store):
    orch = make_orchestrator()
    run = store.create_run("x")
    try:
        orch.resume(run.id, {"approved": True})
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
