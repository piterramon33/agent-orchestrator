import pytest
from conftest import plan, reflect
from fastapi.testclient import TestClient

from orchestrator import api
from orchestrator.llm import ScriptedLLM


class InlineDispatcher:
    """Runs tasks synchronously instead of sending them to Celery."""

    def __init__(self, orchestrator):
        self.orch = orchestrator

    def start(self, run_id):
        self.orch.start(run_id)

    def resume(self, run_id, decision):
        self.orch.resume(run_id, decision)

    def replay(self, run_id, from_step):
        self.orch.replay(run_id, from_step)


@pytest.fixture
def client(make_orchestrator, store, registry):
    orch = make_orchestrator()
    api.app.dependency_overrides = {
        api.get_store: lambda: store,
        api.get_registry: lambda: registry,
        api.get_dispatcher: lambda: InlineDispatcher(orch),
    }
    yield TestClient(api.app)
    api.app.dependency_overrides = {}


def test_full_approval_flow_over_http(client, llm):
    llm.push(
        plan("send it"),
        ScriptedLLM.tool_call("send_email", {"to": "a@b.co", "subject": "s", "body": "b"}, "tu_1"),
        reflect("finish", answer="sent"),
    )
    created = client.post("/runs", json={"goal": "send the email"})
    assert created.status_code == 202
    run_id = created.json()["id"]

    run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "awaiting_approval"
    assert run["pending_approval"]["tool"] == "send_email"

    decided = client.post(f"/runs/{run_id}/approval", json={"approved": True, "reviewer": "bob"})
    assert decided.status_code == 202
    run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "completed" and run["final_answer"] == "sent"

    steps = client.get(f"/runs/{run_id}/steps").json()
    assert [s["node"] for s in steps] == ["plan", "act", "approve", "approve", "execute", "reflect"]
    assert client.get(f"/runs/{run_id}/approvals").json()[0]["reviewer"] == "bob"

    again = client.post(f"/runs/{run_id}/approval", json={"approved": True})
    assert again.status_code == 409


def test_tools_and_404(client):
    tools = client.get("/tools").json()
    assert {t["name"]: t["risk"] for t in tools}["send_email"] == "high"
    assert client.get("/runs/nope").status_code == 404
    assert client.post("/runs", json={"goal": ""}).status_code == 422
