"""The send_email tool: one plain-text email, written to the outbox or sent over SMTP.

ORCH_EMAIL_MODE picks where it goes:

- `outbox` (the default): the message is written as an .eml file under <workspace>/outbox and
  nothing leaves the machine. Safe for development, demos and tests.
- `smtp`: the message is sent through ORCH_SMTP_HOST. Every call still waits for a human to
  approve it, because the tool is registered as high risk.

Failures come back in one of two ways, and the difference matters:

- ToolError, for anything that certainly stopped the message: bad arguments, a recipient
  domain that is not allowed, the server unreachable, login refused, the recipient or the
  message refused. Claude sees the error and the run carries on.
- EmailOutcomeUnknown, when the connection broke after the message was handed over. The server
  may already have delivered it, so this is not something to retry: the run fails, and the
  tool ledger keeps the call as started-but-unfinished, so no retry or replay sends it again.
"""

from __future__ import annotations

import ipaddress
import re
import smtplib
import ssl
from datetime import UTC, datetime
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path

from pydantic import Field, field_validator

from orchestrator.config import Settings
from orchestrator.tools.registry import ToolError, ToolInput

MAX_SUBJECT_CHARS = 200
MAX_BODY_CHARS = 100_000

# One plain address: local part, @, a domain with at least one dot. No display names, lists or
# whitespace, so nothing can be smuggled into the headers.
_ADDRESS = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$")


class SendEmailInput(ToolInput):
    to: str = Field(description="One recipient email address, e.g. ops@example.com.")
    subject: str = Field(description="Subject line, one line of at most 200 characters.")
    body: str = Field(description="Plain-text body, at most 100,000 characters.")

    @field_validator("to")
    @classmethod
    def _one_address(cls, value: str) -> str:
        value = value.strip()
        if len(value) > 254 or not _ADDRESS.match(value):
            raise ValueError("must be a single email address like name@example.com")
        return value

    @field_validator("subject")
    @classmethod
    def _one_line(cls, value: str) -> str:
        if "\r" in value or "\n" in value:
            raise ValueError("must be a single line")
        if len(value) > MAX_SUBJECT_CHARS:
            raise ValueError(f"must be at most {MAX_SUBJECT_CHARS} characters")
        return value

    @field_validator("body")
    @classmethod
    def _not_too_long(cls, value: str) -> str:
        if len(value) > MAX_BODY_CHARS:
            raise ValueError(f"must be at most {MAX_BODY_CHARS} characters")
        return value


class EmailOutcomeUnknown(RuntimeError):
    """The connection failed after the message was handed to the server: it may have been sent."""


def _domain(address: str) -> str:
    return address.rsplit("@", 1)[1].lower()


def _allowed(domain: str, allowed: str) -> bool:
    patterns = [d.strip().lower().lstrip(".") for d in allowed.split(",") if d.strip()]
    if not patterns:
        return True
    return any(domain == p or domain.endswith("." + p) for p in patterns)


def build_message(args: SendEmailInput, sender: str) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = args.to
    msg["Subject"] = args.subject
    msg["Date"] = formatdate(localtime=False, usegmt=True)
    msg["Message-ID"] = make_msgid(domain=_domain(sender) if "@" in sender else None)
    # Quoted-printable keeps the message 7-bit ASCII, which every SMTP server accepts.
    msg.set_content(args.body, cte="quoted-printable")
    return msg


def send_email(args: SendEmailInput, settings: Settings, workspace: Path) -> str:
    if not _allowed(_domain(args.to), settings.email_allowed_domains):
        raise ToolError(
            f"not sent: {_domain(args.to)} is not an allowed recipient domain "
            f"(allowed: {settings.email_allowed_domains})"
        )
    mode = settings.email_mode.strip().lower()
    if mode == "outbox":
        return _to_outbox(args, settings, workspace)
    if mode == "smtp":
        return _over_smtp(args, settings)
    raise ToolError(f"not sent: ORCH_EMAIL_MODE must be 'outbox' or 'smtp', not {mode!r}")


def _to_outbox(args: SendEmailInput, settings: Settings, workspace: Path) -> str:
    msg = build_message(args, settings.smtp_from or "agent@localhost")
    outbox = workspace / "outbox"
    outbox.mkdir(parents=True, exist_ok=True)
    name = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f") + ".eml"
    (outbox / name).write_bytes(bytes(msg))
    # Claude reports this to the user. "Not sent" alone made it say that someone still had to
    # approve the email and release it from the outbox, and no such step exists.
    return (
        f"email to {args.to} saved as outbox/{name}. This deployment runs in outbox mode: emails "
        "are only saved to a file, so it was not delivered and will not be. This is the final "
        "result: no approval, release or other step is pending."
    )


def _over_smtp(args: SendEmailInput, settings: Settings) -> str:
    if not settings.smtp_host or not settings.smtp_from:
        raise ToolError("not sent: email is not configured (ORCH_SMTP_HOST and ORCH_SMTP_FROM)")
    security = settings.smtp_security.strip().lower()
    if security not in {"starttls", "ssl", "none"}:
        raise ToolError("not sent: ORCH_SMTP_SECURITY must be starttls, ssl or none")
    if security == "none" and settings.smtp_username and not _is_loopback(settings.smtp_host):
        raise ToolError(
            "not sent: refusing to log in without TLS (the password would travel in clear); "
            "set ORCH_SMTP_SECURITY to starttls or ssl"
        )
    msg = build_message(args, settings.smtp_from)
    context = ssl.create_default_context()
    timeout = settings.smtp_timeout_seconds

    try:
        if security == "ssl":
            conn: smtplib.SMTP = smtplib.SMTP_SSL(
                settings.smtp_host, settings.smtp_port, timeout=timeout, context=context
            )
        else:
            conn = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=timeout)
    except (OSError, smtplib.SMTPException) as exc:
        raise ToolError(f"not sent: could not reach the mail server ({_reason(exc)})") from exc

    try:
        try:
            conn.ehlo()
            if security == "starttls":
                conn.starttls(context=context)
                conn.ehlo()
            if settings.smtp_username:
                conn.login(settings.smtp_username, settings.smtp_password)
        except (OSError, smtplib.SMTPException) as exc:
            raise ToolError(
                f"not sent: the mail server refused the session ({_reason(exc)})"
            ) from exc

        try:
            conn.send_message(msg)
        except smtplib.SMTPRecipientsRefused as exc:
            raise ToolError(f"not sent: the mail server refused {args.to}") from exc
        except smtplib.SMTPSenderRefused as exc:
            raise ToolError(
                f"not sent: the mail server refused the sender ({exc.smtp_code})"
            ) from exc
        except smtplib.SMTPDataError as exc:
            raise ToolError(
                f"not sent: the mail server refused the message ({exc.smtp_code})"
            ) from exc
        except (OSError, smtplib.SMTPException) as exc:
            # The message may have reached the server before the connection broke.
            # No address here: this message ends up in the logs.
            raise EmailOutcomeUnknown(
                f"the connection to the mail server failed while sending ({_reason(exc)}); "
                "the email may or may not have been sent"
            ) from exc
    finally:
        try:
            conn.quit()
        except (OSError, smtplib.SMTPException):
            pass
        conn.close()
    return f"email sent to {args.to} (Message-ID {msg['Message-ID']})"


def _is_loopback(host: str) -> bool:
    """A relay on this machine: a password sent to it without TLS never leaves the host."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _reason(exc: BaseException) -> str:
    """A short reason for the model and the logs, never the server's whole reply."""
    code = getattr(exc, "smtp_code", None)
    return f"{type(exc).__name__} {code}" if code else type(exc).__name__
