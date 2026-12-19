"""A small SMTP server on 127.0.0.1 for the send_email tests. It speaks enough of the protocol
for smtplib (EHLO, AUTH PLAIN, MAIL, RCPT, DATA, RSET, NOOP, QUIT), keeps what it receives,
and can be told to fail at a given point."""

from __future__ import annotations

import base64
import socketserver
import threading
from dataclasses import dataclass, field
from email import message_from_bytes
from email.message import Message


@dataclass
class Received:
    sender: str
    recipients: list[str]
    data: bytes

    @property
    def message(self) -> Message:
        return message_from_bytes(self.data)


@dataclass
class Behaviour:
    refuse_recipients: bool = False  # 550 to RCPT TO
    refuse_auth: bool = False  # 535 to AUTH
    reject_data: bool = False  # 554 after the message
    drop_after_data: bool = False  # keep the message, then hang up without answering
    require_auth: bool = False


@dataclass
class FakeSMTP:
    behaviour: Behaviour = field(default_factory=Behaviour)
    received: list[Received] = field(default_factory=list)
    logins: list[tuple[str, str]] = field(default_factory=list)
    host: str = "127.0.0.1"
    port: int = 0


class _Handler(socketserver.StreamRequestHandler):
    timeout = 10

    def reply(self, line: str) -> None:
        self.wfile.write(line.encode() + b"\r\n")
        self.wfile.flush()

    def handle(self) -> None:
        state: FakeSMTP = self.server.state  # type: ignore[attr-defined]
        b = state.behaviour
        sender, recipients, authed = "", [], False
        self.reply("220 fake.smtp ESMTP ready")
        while True:
            raw = self.rfile.readline()
            if not raw:
                return
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            verb = line.split(" ", 1)[0].upper()
            arg = line[len(verb) :].strip()
            if verb in {"EHLO", "HELO"}:
                self.wfile.write(b"250-fake.smtp\r\n250-AUTH PLAIN\r\n250 8BITMIME\r\n")
                self.wfile.flush()
            elif verb == "AUTH":
                if b.refuse_auth:
                    self.reply("535 5.7.8 authentication failed")
                    continue
                _, _, payload = arg.partition(" ")
                _, user, password = base64.b64decode(payload).decode().split("\0")
                state.logins.append((user, password))
                authed = True
                self.reply("235 2.7.0 authenticated")
            elif verb == "MAIL":
                if b.require_auth and not authed:
                    self.reply("530 5.7.0 authentication required")
                    continue
                sender, recipients = arg.split(":", 1)[1].split()[0].strip("<>"), []
                self.reply("250 OK")
            elif verb == "RCPT":
                if b.refuse_recipients:
                    self.reply("550 5.1.1 no such user")
                    continue
                recipients.append(arg.split(":", 1)[1].strip().strip("<>"))
                self.reply("250 OK")
            elif verb == "DATA":
                self.reply("354 end with <CRLF>.<CRLF>")
                lines = []
                while True:
                    chunk = self.rfile.readline()
                    if not chunk or chunk == b".\r\n":
                        break
                    lines.append(chunk[1:] if chunk.startswith(b"..") else chunk)
                data = b"".join(lines)
                if b.drop_after_data:
                    state.received.append(Received(sender, recipients, data))
                    return  # hang up: the client cannot know whether it went through
                if b.reject_data:
                    self.reply("554 5.6.0 message rejected")
                    continue
                state.received.append(Received(sender, recipients, data))
                self.reply("250 OK queued")
            elif verb in {"RSET", "NOOP"}:
                self.reply("250 OK")
            elif verb == "QUIT":
                self.reply("221 bye")
                return
            else:
                self.reply("502 command not implemented")


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


def start(behaviour: Behaviour | None = None) -> tuple[FakeSMTP, callable]:
    """Start a server; returns its state and a function that stops it."""
    state = FakeSMTP(behaviour=behaviour or Behaviour())
    server = _Server(("127.0.0.1", 0), _Handler)
    server.state = state  # type: ignore[attr-defined]
    state.port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def stop() -> None:
        server.shutdown()
        server.server_close()

    return state, stop
