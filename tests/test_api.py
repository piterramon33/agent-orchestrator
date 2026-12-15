import pytest
from conftest import plan, reflect
from fastapi.testclient import TestClient

from orchestrator import api, auth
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


BOB = "bob-token-0123456789abcdef"  # submit + approve
EVE = "eve-token-0123456789abcdef"  # submit + approve
SAM = "sam-token-0123456789abcdef"  # submit only
ANN = "ann-token-0123456789abcdef"  # approve only
EMAIL = {"to": "a@b.co", "subject": "s", "body": "b"}


def as_(token):
    return {"authorization": f"Bearer {token}"}


@pytest.fixture
def anon(make_orchestrator, store, registry):
    """A client with no credentials; the API is configured with tokens for bob and eve."""
    orch = make_orchestrator()
    tokens = auth.AuthConfig(
        tokens=auth.parse_tokens(f"bob:{BOB},eve:{EVE},sam:{SAM}:submit,ann:{ANN}:approve")
    )
    api.app.dependency_overrides = {
        api.get_store: lambda: store,
        api.get_registry: lambda: registry,
        api.get_dispatcher: lambda: InlineDispatcher(orch),
        auth.get_auth_config: lambda: tokens,
    }
    yield TestClient(api.app)
    api.app.dependency_overrides = {}


@pytest.fixture
def client(anon):
    anon.headers["authorization"] = f"Bearer {BOB}"
    return anon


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

    assert run["created_by"] == "bob"
    assert run["updated_at"].endswith("Z")  # times always carry their zone, even from SQLite

    # bob started the run, so bob may not approve it
    own = client.post(f"/runs/{run_id}/approval", json={"approved": True})
    assert own.status_code == 403 and "someone else" in own.json()["detail"]

    # a reviewer name in the body is ignored: the token decides who approved
    decided = client.post(
        f"/runs/{run_id}/approval",
        json={"approved": True, "reviewer": "mallory"},
        headers=as_(EVE),
    )
    assert decided.status_code == 202
    run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "completed" and run["final_answer"] == "sent"

    steps = client.get(f"/runs/{run_id}/steps").json()
    assert [s["node"] for s in steps] == ["plan", "act", "approve", "approve", "execute", "reflect"]
    assert client.get(f"/runs/{run_id}/approvals").json()[0]["reviewer"] == "eve"

    again = client.post(f"/runs/{run_id}/approval", json={"approved": True}, headers=as_(EVE))
    assert again.status_code == 409


def test_tools_and_404(client):
    tools = client.get("/tools").json()
    assert {t["name"]: t["risk"] for t in tools}["send_email"] == "high"
    assert client.get("/runs/nope").status_code == 404
    assert client.post("/runs", json={"goal": ""}).status_code == 422


def test_every_route_but_health_needs_a_token(anon):
    assert anon.get("/health").status_code == 200
    for method, path in [
        ("get", "/tools"),
        ("post", "/runs"),
        ("get", "/runs/x"),
        ("get", "/runs/x/steps"),
        ("get", "/runs/x/approvals"),
        ("post", "/runs/x/approval"),
        ("post", "/runs/x/replay"),
    ]:
        resp = getattr(anon, method)(path)
        assert resp.status_code == 401, (method, path)
        assert resp.headers["www-authenticate"] == "Bearer"
    bad = anon.get("/tools", headers={"authorization": "Bearer not-a-real-token-at-all"})
    assert bad.status_code == 401
    assert anon.get("/tools", headers={"authorization": f"Basic {BOB}"}).status_code == 401


def test_reviewer_is_the_token_owner(anon, llm):
    llm.push(
        plan("send it"),
        ScriptedLLM.tool_call("send_email", {"to": "a@b.co", "subject": "s", "body": "b"}, "tu_1"),
        reflect("finish", answer="not sent"),
    )
    bob = {"authorization": f"Bearer {BOB}"}
    run_id = anon.post("/runs", json={"goal": "send it"}, headers=bob).json()["id"]
    eve = {"authorization": f"Bearer {EVE}"}
    resp = anon.post(f"/runs/{run_id}/approval", json={"approved": False}, headers=eve)
    assert resp.status_code == 202
    assert anon.get(f"/runs/{run_id}/approvals", headers=bob).json()[0]["reviewer"] == "eve"


def test_fails_closed_without_configured_tokens(anon):
    api.app.dependency_overrides[auth.get_auth_config] = lambda: auth.AuthConfig(tokens={})
    resp = anon.get("/tools", headers={"authorization": f"Bearer {BOB}"})
    assert resp.status_code == 503
    api.app.dependency_overrides[auth.get_auth_config] = lambda: auth.AuthConfig(
        tokens={}, disabled=True
    )
    assert anon.get("/tools").status_code == 200


def test_token_parsing():
    both = auth.parse_tokens(" alice : 0123456789abcdef0 ,")
    assert both == {"0123456789abcdef0": auth.Principal("alice", auth.ROLES)}
    only = auth.parse_tokens("bob:0123456789abcdef1:approve,cy:0123456789abcdef2:submit+approve")
    assert only["0123456789abcdef1"].roles == {"approve"}
    assert only["0123456789abcdef2"].roles == auth.ROLES
    with pytest.raises(ValueError, match="too short"):
        auth.parse_tokens("alice:short")
    with pytest.raises(ValueError, match="name:token"):
        auth.parse_tokens("just-a-token-without-a-name")
    with pytest.raises(ValueError, match="unknown role"):
        auth.parse_tokens("alice:0123456789abcdef0:admin")


def test_list_runs_filters_by_status(client, llm, store):
    llm.push(
        plan("send it"),
        ScriptedLLM.tool_call("send_email", {"to": "a@b.co", "subject": "s", "body": "b"}, "tu_1"),
    )
    waiting = client.post("/runs", json={"goal": "needs approval"}).json()["id"]
    done = store.create_run("already finished")
    store.update_run(done.id, status="completed")

    queue = client.get("/runs", params={"status": "awaiting_approval"}).json()
    assert [r["id"] for r in queue] == [waiting]
    assert queue[0]["pending_approval"]["tool"] == "send_email"
    assert {r["id"] for r in client.get("/runs").json()} == {waiting, done.id}
    assert len(client.get("/runs", params={"limit": 1}).json()) == 1
    assert client.get("/runs", params={"status": "bogus"}).status_code == 422
    assert client.get("/runs", params={"limit": 0}).status_code == 422


def test_review_page_is_public_and_locked_down(anon):
    page = anon.get("/review")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    csp = page.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    assert "Bearer" in page.text and "innerHTML" not in page.text


def _paused_run(anon, llm, token=BOB):
    llm.push(plan("send it"), ScriptedLLM.tool_call("send_email", EMAIL, "tu_1"))
    run_id = anon.post("/runs", json={"goal": "send it"}, headers=as_(token)).json()["id"]
    assert anon.get(f"/runs/{run_id}", headers=as_(token)).json()["status"] == "awaiting_approval"
    return run_id


def test_roles_limit_what_a_token_can_do(anon, llm):
    # approve-only tokens cannot start runs; submit-only tokens cannot approve
    assert anon.post("/runs", json={"goal": "x"}, headers=as_(ANN)).status_code == 403
    run_id = _paused_run(anon, llm, token=SAM)
    denied = anon.post(f"/runs/{run_id}/approval", json={"approved": True}, headers=as_(BOB))
    assert denied.status_code == 202  # bob has both roles and did not start it
    run_id = _paused_run(anon, llm, token=BOB)
    resp = anon.post(f"/runs/{run_id}/approval", json={"approved": True}, headers=as_(SAM))
    assert resp.status_code == 403 and "approve" in resp.json()["detail"]
    llm.push(reflect("finish", answer="ok"))
    ok = anon.post(f"/runs/{run_id}/approval", json={"approved": True}, headers=as_(ANN))
    assert ok.status_code == 202
    assert anon.get(f"/runs/{run_id}", headers=as_(ANN)).json()["status"] == "completed"


def test_self_approval_can_be_allowed_for_single_user_setups(anon, llm):
    config = auth.AuthConfig(tokens=auth.parse_tokens(f"bob:{BOB}"), allow_self_approval=True)
    api.app.dependency_overrides[auth.get_auth_config] = lambda: config
    run_id = _paused_run(anon, llm)
    llm.push(reflect("finish", answer="ok"))
    resp = anon.post(f"/runs/{run_id}/approval", json={"approved": True}, headers=as_(BOB))
    assert resp.status_code == 202


def test_cancel_a_paused_run(anon, llm):
    run_id = _paused_run(anon, llm)
    resp = anon.post(f"/runs/{run_id}/cancel", headers=as_(ANN))
    assert resp.status_code == 200 and resp.json()["status"] == "cancelled"
    assert resp.json()["error"] == "cancelled by ann"
    late = anon.post(f"/runs/{run_id}/approval", json={"approved": True}, headers=as_(EVE))
    assert late.status_code == 409
    assert anon.post(f"/runs/{run_id}/cancel", headers=as_(BOB)).status_code == 409
    steps = anon.get(f"/runs/{run_id}/steps", headers=as_(BOB)).json()
    assert steps[-1]["node"] == "cancel"


def test_expired_approvals_cannot_be_approved(anon, llm, store):
    from datetime import UTC, datetime, timedelta

    run_id = _paused_run(anon, llm)
    store.update_run(run_id, approval_expires_at=datetime.now(UTC) - timedelta(seconds=1))
    resp = anon.post(f"/runs/{run_id}/approval", json={"approved": True}, headers=as_(EVE))
    assert resp.status_code == 409
    run = anon.get(f"/runs/{run_id}", headers=as_(BOB)).json()
    assert run["status"] == "expired" and run["error"] == "approval window expired"
    queue = anon.get("/runs", params={"status": "awaiting_approval"}, headers=as_(BOB)).json()
    assert queue == []
