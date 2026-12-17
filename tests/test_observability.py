"""Step 4: structured logs, /metrics, /ready, the request id, and the deployment settings."""

import io
import json
import logging

import pytest
from conftest import plan, reflect
from fastapi.testclient import TestClient
from test_api import BOB, EMAIL, EVE, InlineDispatcher, as_

from orchestrator import api, auth, logs
from orchestrator.config import Settings, task_limits
from orchestrator.llm import ScriptedLLM

METRICS = "metrics-token-0123456789"

# -- logs ---------------------------------------------------------------------------------------


@pytest.fixture
def captured():
    """Logging configured as in production, writing to a buffer; restored afterwards."""
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    buffer = io.StringIO()

    def use(fmt):
        logs.configure(fmt, "INFO")
        root.handlers[0].stream = buffer
        return buffer

    yield use
    root.handlers[:], level = saved
    root.setLevel(level)


def test_json_logs_carry_the_bound_run_and_extra_fields(captured):
    out = captured("json")
    with logs.bind(run_id="run-1"):
        logging.getLogger("orchestrator.test").info(
            "run paused", extra={"event": "run.paused", "tool": "send_email"}
        )
    logging.getLogger("orchestrator.test").info("outside")

    first, second = (json.loads(line) for line in out.getvalue().splitlines())
    assert first["message"] == "run paused" and first["level"] == "INFO"
    assert first["run_id"] == "run-1" and first["event"] == "run.paused"
    assert first["tool"] == "send_email"
    assert first["time"].endswith("+00:00")
    assert "run_id" not in second  # the binding ends with the block


def test_json_logs_keep_the_traceback_in_one_line(captured):
    out = captured("json")
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("orchestrator.test").exception("run failed")
    (line,) = out.getvalue().splitlines()
    assert "ValueError: boom" in json.loads(line)["exc_info"]


def test_text_logs_show_fields_as_pairs(captured):
    out = captured("text")
    with logs.bind(run_id="run-2"):
        logging.getLogger("orchestrator.test").info("hello", extra={"status": "completed"})
    assert "hello [run_id=run-2 status=completed]" in out.getvalue()


def test_a_run_logs_its_events_without_its_content(captured, make_orchestrator, store, llm):
    out = captured("json")
    llm.push(
        plan("send it"),
        ScriptedLLM.tool_call("send_email", EMAIL, "tu_1"),
        reflect("finish", answer="SECRET-ANSWER"),
    )
    orch = make_orchestrator()
    run = store.create_run("SECRET-GOAL")
    orch.start(run.id)
    orch.resume(run.id, {"approved": True, "reviewer": "eve", "tool_use_id": "tu_1"})

    entries = [json.loads(line) for line in out.getvalue().splitlines()]
    events = [e.get("event") for e in entries if e.get("event")]
    assert events == ["run.started", "run.paused", "approval.decided", "run.finished"]
    finished = entries[-1]
    assert finished["status"] == "completed" and finished["run_id"] == run.id
    text = out.getvalue()
    for secret in ("SECRET-GOAL", "SECRET-ANSWER", EMAIL["to"]):
        assert secret not in text


# -- the API: request id, /ready, /metrics ---------------------------------------------------------


@pytest.fixture
def client(make_orchestrator, store, registry):
    orch = make_orchestrator()
    tokens = auth.AuthConfig(tokens=auth.parse_tokens(f"bob:{BOB},eve:{EVE}"))
    api.app.dependency_overrides = {
        api.get_store: lambda: store,
        api.get_registry: lambda: registry,
        api.get_dispatcher: lambda: InlineDispatcher(orch),
        auth.get_auth_config: lambda: tokens,
        api.get_metrics_token: lambda: METRICS,
        api.get_readiness_checks: lambda: {"database": lambda: None, "redis": lambda: None},
    }
    yield TestClient(api.app)
    api.app.dependency_overrides = {}


def test_every_response_has_a_request_id(client):
    assert len(client.get("/health").headers["x-request-id"]) == 32
    echoed = client.get("/health", headers={"x-request-id": "abc-123"})
    assert echoed.headers["x-request-id"] == "abc-123"


def test_ready_reports_which_dependency_is_down(client):
    assert client.get("/ready").json() == {
        "status": "ok",
        "checks": {"database": "ok", "redis": "ok"},
    }

    def down():
        raise ConnectionError("no route")

    api.app.dependency_overrides[api.get_readiness_checks] = lambda: {
        "database": lambda: None,
        "redis": down,
    }
    resp = client.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["checks"] == {"database": "ok", "redis": "unavailable"}


def test_metrics_need_their_own_token(client):
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers=as_(BOB)).status_code == 401  # an API token won't do
    assert client.get("/metrics", headers=as_(METRICS)).status_code == 200

    api.app.dependency_overrides[api.get_metrics_token] = lambda: ""
    assert client.get("/metrics", headers=as_(METRICS)).status_code == 503  # never open


def _sample(body: str, name: str) -> float:
    for line in body.splitlines():
        key, _, value = line.rpartition(" ")
        if key == name:
            return float(value)
    raise AssertionError(f"{name} not in metrics")


def _with_usage(response, **usage):
    response.usage = usage
    return response


def test_metrics_report_runs_approvals_steps_and_tokens(client, llm):
    llm.push(
        _with_usage(plan("send it"), input_tokens=40, cache_read_input_tokens=200),
        ScriptedLLM.tool_call("send_email", EMAIL, "tu_1"),
        reflect("finish", answer="sent"),
    )
    run_id = client.post("/runs", json={"goal": "send"}, headers=as_(BOB)).json()["id"]
    paused = client.get("/metrics", headers=as_(METRICS)).text
    assert _sample(paused, "orchestrator_approvals_pending") == 1
    assert _sample(paused, "orchestrator_approval_oldest_pending_seconds") >= 0
    assert _sample(paused, 'orchestrator_runs{status="awaiting_approval"}') == 1

    client.post(f"/runs/{run_id}/approval", json={"approved": True}, headers=as_(EVE))
    body = client.get("/metrics", headers=as_(METRICS)).text

    assert _sample(body, 'orchestrator_runs{status="completed"}') == 1
    assert _sample(body, "orchestrator_approvals_pending") == 0
    assert _sample(body, 'orchestrator_approvals_total{decision="approved"}') == 1
    assert _sample(body, "orchestrator_approval_wait_seconds_count") == 1
    assert _sample(body, 'orchestrator_approval_wait_seconds_bucket{le="60.0"}') == 1
    assert _sample(body, 'orchestrator_step_duration_seconds_count{node="plan"}') == 1
    assert _sample(body, 'orchestrator_step_errors_total{node="plan"}') == 0
    tokens = "orchestrator_claude_tokens_total"
    assert _sample(body, f'{tokens}{{kind="input",model="unknown"}}') == 40
    assert _sample(body, f'{tokens}{{kind="cache_read_input",model="unknown"}}') == 200
    posted = 'orchestrator_http_requests_total{method="POST",route="/runs",status="202"}'
    assert _sample(body, posted) >= 1
    assert run_id not in body  # no per-run labels


# -- deployment settings ---------------------------------------------------------------------------


def test_settings_read_secret_files(tmp_path, monkeypatch):
    # Environment variables win over secret files; make sure none are set here.
    for name in ("ORCH_API_TOKENS", "ORCH_DATABASE_PASSWORD", "ORCH_DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "orch_api_tokens").write_text("ops:from-a-secret-file-0123\n")
    (tmp_path / "orch_database_password").write_text("p@ss/word")
    settings = Settings(
        _secrets_dir=str(tmp_path),
        _env_file=None,
        database_url="postgresql+psycopg://orchestrator@db:5432/orchestrator",
    )
    assert settings.api_tokens == "ops:from-a-secret-file-0123", "secret file not read"
    # The password is applied to the URL, escaped, without being written in the URL setting.
    assert settings.database_dsn == (
        "postgresql+psycopg://orchestrator:p%40ss%2Fword@db:5432/orchestrator"
    )


def test_the_broker_waits_longer_than_any_task_can_run():
    limits = task_limits(30 * 60)
    settings = Settings(_env_file=None, task_time_limit_seconds=30 * 60)
    # A killed worker's task comes back before the API gives up on its run.
    assert settings.abandoned_after_seconds > limits["visibility"]
    assert limits["soft"] < limits["hard"]
    # A task can wait reserved for one full run, then run for another, before it is acked.
    assert limits["visibility"] > 2 * limits["hard"]
