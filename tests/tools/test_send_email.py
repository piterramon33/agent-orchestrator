"""send_email: the outbox, real SMTP against a local fake server, and what each failure means."""

from __future__ import annotations

import smtplib
from email import message_from_bytes, policy
from pathlib import Path
from typing import ClassVar

import fake_smtp
import pytest
from conftest import plan, reflect
from langgraph.checkpoint.memory import InMemorySaver

from orchestrator.config import get_settings
from orchestrator.graph import UNKNOWN_OUTCOME, build_graph
from orchestrator.llm import ScriptedLLM
from orchestrator.runner import Orchestrator
from orchestrator.tools.mail import EmailOutcomeUnknown

EMAIL = {"to": "ops@example.com", "subject": "Weekly report", "body": "All green.\nNo incidents."}


def _settings(monkeypatch, **values) -> None:
    for name, value in values.items():
        monkeypatch.setenv(f"ORCH_{name.upper()}", str(value))
    get_settings.cache_clear()


def _outbox() -> list[Path]:
    box = Path(get_settings().workspace_dir) / "outbox"
    return sorted(box.glob("*.eml")) if box.exists() else []


@pytest.fixture
def smtp(monkeypatch):
    """A fake SMTP server, with the tool pointed at it."""
    servers = []

    def _start(**behaviour):
        state, stop = fake_smtp.start(fake_smtp.Behaviour(**behaviour))
        servers.append(stop)
        _settings(
            monkeypatch,
            email_mode="smtp",
            smtp_host=state.host,
            smtp_port=state.port,
            smtp_security="none",
            smtp_from="agent@example.org",
            smtp_timeout_seconds=5,
        )
        return state

    yield _start
    for stop in servers:
        stop()


# -- the tool and its arguments -----------------------------------------------------------------


def test_send_email_is_high_risk_and_needs_approval(registry):
    assert registry.requires_approval("send_email")


@pytest.mark.parametrize(
    "bad",
    [
        {"to": "not-an-address"},
        {"to": "a@example.com, b@example.com"},  # one recipient only
        {"to": "ops@example.com\nBcc: everyone@example.com"},  # header injection
        {"subject": "Hello\r\nBcc: everyone@example.com"},
        {"subject": "x" * 201},
        {"body": "x" * 100_001},
    ],
)
def test_invalid_arguments_are_refused_before_anything_is_sent(registry, bad):
    result = registry.execute("send_email", EMAIL | bad)
    assert not result.ok and result.content.startswith("Invalid input for send_email")
    assert _outbox() == []


# -- outbox mode (the default) ------------------------------------------------------------------


def test_outbox_mode_writes_a_complete_message_and_sends_nothing(registry):
    result = registry.execute("send_email", EMAIL)

    assert result.ok and "outbox mode" in result.content
    # Claude relays this text: it must not read as delivered, nor as waiting for someone.
    assert "not delivered and will not be" in result.content
    assert "no approval, release or other step is pending" in result.content
    [eml] = _outbox()
    msg = message_from_bytes(eml.read_bytes())
    assert msg["To"] == "ops@example.com" and msg["Subject"] == "Weekly report"
    assert msg["Message-ID"] and msg["Date"]
    assert msg.get_content_type() == "text/plain"
    assert msg.get_payload(decode=True).decode() == "All green.\nNo incidents.\n"


def test_non_ascii_text_survives(registry):
    registry.execute("send_email", EMAIL | {"subject": "Informe ñandú €", "body": "Café ✓"})
    raw = _outbox()[0].read_bytes()
    assert raw.isascii()  # encoded for the wire (MIME), as SMTP expects
    msg = message_from_bytes(raw, policy=policy.default)
    assert msg["Subject"] == "Informe ñandú €"
    assert msg.get_content() == "Café ✓\n"


def test_recipient_domains_can_be_restricted(registry, monkeypatch):
    _settings(monkeypatch, email_allowed_domains="example.com, partner.org")
    assert registry.execute("send_email", EMAIL | {"to": "a@mail.example.com"}).ok  # subdomain
    assert registry.execute("send_email", EMAIL | {"to": "b@partner.org"}).ok

    result = registry.execute("send_email", EMAIL | {"to": "x@evil-example.com"})
    assert not result.ok and "not an allowed recipient domain" in result.content
    assert len(_outbox()) == 2


def test_an_unknown_mode_is_an_error_not_a_silent_success(registry, monkeypatch):
    _settings(monkeypatch, email_mode="carrier-pigeon")
    result = registry.execute("send_email", EMAIL)
    assert not result.ok and "ORCH_EMAIL_MODE" in result.content


# -- smtp mode ----------------------------------------------------------------------------------


def test_smtp_mode_delivers_to_the_server(registry, smtp):
    server = smtp()
    result = registry.execute("send_email", EMAIL)

    assert result.ok and result.content.startswith("email sent to ops@example.com")
    [got] = server.received
    assert got.sender == "agent@example.org" and got.recipients == ["ops@example.com"]
    assert got.message["Subject"] == "Weekly report"
    assert got.message["From"] == "agent@example.org"
    assert _outbox() == []  # sent, not written to the outbox


def test_smtp_login_uses_the_configured_credentials(registry, smtp, monkeypatch):
    server = smtp(require_auth=True)
    _settings(monkeypatch, smtp_username="agent", smtp_password="app-password-123")

    assert registry.execute("send_email", EMAIL).ok
    assert server.logins == [("agent", "app-password-123")]


def test_no_login_without_tls_except_to_a_local_relay(registry, monkeypatch):
    _settings(
        monkeypatch,
        email_mode="smtp",
        smtp_host="smtp.example.com",
        smtp_security="none",
        smtp_username="agent",
        smtp_password="pw",
        smtp_from="agent@example.org",
    )
    result = registry.execute("send_email", EMAIL)
    assert not result.ok and "refusing to log in without TLS" in result.content


def test_an_unknown_outcome_does_not_put_the_address_in_the_logs(registry, smtp):
    smtp(drop_after_data=True)
    with pytest.raises(EmailOutcomeUnknown) as info:
        registry.execute("send_email", EMAIL)
    assert "ops@example.com" not in str(info.value)


def test_smtp_mode_without_a_host_is_not_configured(registry, monkeypatch):
    _settings(monkeypatch, email_mode="smtp", smtp_host="", smtp_from="agent@example.org")
    result = registry.execute("send_email", EMAIL)
    assert not result.ok and "not configured" in result.content


@pytest.mark.parametrize(
    ("behaviour", "expected"),
    [
        ({"refuse_recipients": True}, "refused ops@example.com"),
        ({"refuse_auth": True}, "refused the session"),
        ({"reject_data": True}, "refused the message (554)"),
    ],
)
def test_a_refusal_is_reported_as_not_sent(registry, smtp, monkeypatch, behaviour, expected):
    server = smtp(**behaviour)
    if behaviour.get("refuse_auth"):
        _settings(monkeypatch, smtp_username="agent", smtp_password="wrong")

    result = registry.execute("send_email", EMAIL)
    assert not result.ok
    assert result.content.startswith("not sent") and expected in result.content
    assert server.received == []


def test_an_unreachable_server_is_reported_as_not_sent(registry, smtp, monkeypatch):
    server = smtp()
    _settings(monkeypatch, smtp_port=1)  # nothing listens there
    result = registry.execute("send_email", EMAIL)
    assert not result.ok and "could not reach the mail server" in result.content
    assert server.received == []


def test_a_connection_lost_after_the_message_is_an_unknown_outcome(registry, smtp):
    server = smtp(drop_after_data=True)
    with pytest.raises(EmailOutcomeUnknown):
        registry.execute("send_email", EMAIL)
    assert len(server.received) == 1  # the server did get it


def test_an_unknown_outcome_is_never_sent_twice(memory, store, smtp, registry):
    """End to end: the run fails, and approving or replaying it does not send again."""
    server = smtp(drop_after_data=True)
    llm = ScriptedLLM().push(plan("email"), ScriptedLLM.tool_call("send_email", EMAIL, "tu_m"))
    graph = build_graph(
        llm=llm, registry=registry, memory=memory, step_log=store, checkpointer=InMemorySaver()
    )
    orch = Orchestrator(graph, store)
    run = store.create_run("email ops")
    assert orch.start(run.id).status == "awaiting_approval"

    outcome = orch.resume(run.id, {"approved": True, "reviewer": "bob"})
    assert outcome.status == "failed" and "EmailOutcomeUnknown" in outcome.error
    assert len(server.received) == 1

    server.behaviour.drop_after_data = False  # the server is fine again
    llm.push(reflect("finish", answer="checked"))
    assert orch.replay(run.id).status == "completed"
    assert len(server.received) == 1  # not sent a second time
    last = graph.get_state(orch.config(run.id)).values["observations"][-1]
    assert last["ok"] is False and last["content"] == UNKNOWN_OUTCOME


class _RecordingSMTP:
    """Stands in for smtplib.SMTP / SMTP_SSL to check the TLS handshake order."""

    calls: ClassVar[list[tuple]] = []

    def __init__(self, host, port, timeout=None, context=None):
        self.calls.append(("connect", type(self).__name__, host, port, context is not None))

    def ehlo(self):
        self.calls.append(("ehlo",))

    def starttls(self, context=None):
        self.calls.append(("starttls", context is not None))

    def login(self, user, password):
        self.calls.append(("login", user))

    def send_message(self, msg):
        self.calls.append(("send", msg["To"]))

    def quit(self):
        self.calls.append(("quit",))

    def close(self):
        pass


class _RecordingSMTPSSL(_RecordingSMTP):
    pass


@pytest.mark.parametrize(
    ("security", "expected"),
    [
        (
            "starttls",
            [
                ("connect", "_RecordingSMTP", "smtp.example.com", 587, False),
                ("ehlo",), ("starttls", True), ("ehlo",), ("login", "agent"),
                ("send", "ops@example.com"), ("quit",),
            ],
        ),
        (
            "ssl",
            [
                ("connect", "_RecordingSMTPSSL", "smtp.example.com", 587, True),
                ("ehlo",), ("login", "agent"), ("send", "ops@example.com"), ("quit",),
            ],
        ),
    ],
)
def test_tls_is_set_up_before_logging_in(registry, monkeypatch, security, expected):
    monkeypatch.setattr(smtplib, "SMTP", _RecordingSMTP)
    monkeypatch.setattr(smtplib, "SMTP_SSL", _RecordingSMTPSSL)
    _RecordingSMTP.calls = []
    _settings(
        monkeypatch,
        email_mode="smtp",
        smtp_host="smtp.example.com",
        smtp_security=security,
        smtp_username="agent",
        smtp_password="pw",
        smtp_from="agent@example.org",
    )
    assert registry.execute("send_email", EMAIL).ok
    assert _RecordingSMTP.calls == expected
