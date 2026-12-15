import hashlib
import hmac
import json

import httpx
from conftest import plan, reflect

from orchestrator.llm import ScriptedLLM
from orchestrator.notify import SIGNATURE_HEADER, WebhookNotifier, approval_event

EMAIL = {"to": "a@b.co", "subject": "s", "body": "b"}


class Recorder:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def approval_requested(self, run_id, goal, request):
        self.calls.append((run_id, goal, request))
        if self.fail:
            raise RuntimeError("notifier exploded")


def _pause(llm, make_orchestrator, store, notifier):
    llm.push(plan("send it"), ScriptedLLM.tool_call("send_email", EMAIL, "tu_1"))
    orch = make_orchestrator()
    orch.notifier = notifier
    run = store.create_run("email the team")
    return orch, run, orch.start(run.id)


def test_pausing_for_approval_notifies(llm, make_orchestrator, store):
    notifier = Recorder()
    _, run, outcome = _pause(llm, make_orchestrator, store, notifier)
    assert outcome.status == "awaiting_approval"
    assert len(notifier.calls) == 1
    run_id, goal, request = notifier.calls[0]
    assert (run_id, goal) == (run.id, "email the team")
    assert request["tool"] == "send_email" and request["input"] == EMAIL


def test_a_failing_notifier_does_not_fail_the_run(llm, make_orchestrator, store):
    orch, run, outcome = _pause(llm, make_orchestrator, store, Recorder(fail=True))
    assert outcome.status == "awaiting_approval"
    assert store.get_run(run.id).status == "awaiting_approval"
    llm.push(reflect("finish", answer="sent"))
    assert orch.resume(run.id, {"approved": True, "reviewer": "r"}).status == "completed"


def test_webhook_posts_a_signed_event():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    notifier = WebhookNotifier(
        "https://hooks.example/approvals",
        secret="s3cret",
        base_url="https://orch.example/",
        transport=httpx.MockTransport(handler),
    )
    request = {"tool": "send_email", "risk": "high", "input": EMAIL, "rationale": "step 1"}
    notifier.approval_requested("run-1", "email the team", request)

    assert len(seen) == 1
    sent = seen[0]
    body = sent.content
    expected = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    assert sent.headers[SIGNATURE_HEADER] == expected
    event = json.loads(body)
    assert event["event"] == "approval_requested" and event["tool"] == "send_email"
    assert event["review_url"] == "https://orch.example/review#run-1"
    assert event["approve_endpoint"] == "https://orch.example/runs/run-1/approval"


def test_webhook_errors_are_swallowed():
    def boom(request):
        raise httpx.ConnectError("unreachable")

    notifier = WebhookNotifier("https://hooks.example", transport=httpx.MockTransport(boom))
    notifier.approval_requested("run-1", "goal", {"tool": "x"})  # must not raise

    unsigned = WebhookNotifier(
        "https://hooks.example", transport=httpx.MockTransport(lambda r: httpx.Response(500))
    )
    unsigned.approval_requested("run-1", "goal", {"tool": "x"})  # logged, not raised


def test_event_without_base_url_has_no_links():
    event = approval_event("r", "g", {"tool": "t"})
    assert event["review_url"] is None and event["approve_endpoint"] is None
