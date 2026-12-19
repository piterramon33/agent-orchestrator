"""http_get: reading pages from a local server, and every way a URL is refused."""

from __future__ import annotations

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from orchestrator.config import get_settings
from orchestrator.tools import web

PAGE = """<!doctype html><html><head><title>Status  page</title>
<style>body { color: red }</style><script>alert("x")</script></head>
<body><h1>All systems</h1><p>API: <b>up</b></p><p>Queue:&nbsp;ok &amp; fast</p>
<noscript>enable js</noscript></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        pass

    def _send(self, status: int, body: bytes, content_type: str, **headers: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parts = urlsplit(self.path)
        query = parse_qs(parts.query)
        if parts.path == "/text":
            self._send(200, b"hello from the server", "text/plain; charset=utf-8")
        elif parts.path == "/latin1":
            self._send(200, "café".encode("latin-1"), "text/plain; charset=iso-8859-1")
        elif parts.path == "/page":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif parts.path == "/json":
            self._send(200, b'{"status": "ok", "items": [1, 2]}', "application/json")
        elif parts.path == "/host":
            self._send(200, self.headers["Host"].encode(), "text/plain")
        elif parts.path == "/big":
            self._send(200, b"a" * 50_000, "text/plain")
        elif parts.path == "/binary":
            self._send(200, b"\x89PNG\r\n\x1a\n" + bytes(100), "image/png")
        elif parts.path == "/missing":
            self._send(404, b"not here", "text/plain")
        elif parts.path == "/redirect":
            self._send(302, b"", "text/plain", Location=query.get("to", ["/text"])[0])
        elif parts.path == "/loop":
            self._send(302, b"", "text/plain", Location="/loop")
        elif parts.path == "/badcharset":
            self._send(200, b"plain words", "text/plain; charset=no-such-charset")
        elif parts.path == "/drip":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            try:
                for _ in range(20):  # each byte well within the per-read timeout
                    self.wfile.write(b".")
                    self.wfile.flush()
                    time.sleep(0.2)
            except ConnectionError:
                pass
        elif parts.path == "/slow":
            time.sleep(2)
            try:
                self._send(200, b"late", "text/plain")
            except ConnectionError:
                pass  # the client gave up, as the test intends
        else:
            self._send(404, b"", "text/plain")


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _settings(monkeypatch, **values) -> None:
    for name, value in values.items():
        monkeypatch.setenv(f"ORCH_{name.upper()}", str(value))
    get_settings.cache_clear()


@pytest.fixture
def local(monkeypatch):
    """Let the tool reach the local test server (loopback is refused by default)."""
    _settings(monkeypatch, http_allow_private="true")


def _get(registry, url):
    return registry.execute("http_get", {"url": url})


# -- reading ------------------------------------------------------------------------------------


def test_http_get_runs_without_approval_but_is_not_low_risk(registry):
    assert not registry.requires_approval("http_get")
    assert registry.risk_of("http_get").value == "medium"


def test_reads_plain_text(registry, server, local):
    result = _get(registry, f"{server}/text")
    assert result.ok
    assert result.content.splitlines()[0] == f"{server}/text (HTTP 200, text/plain)"
    assert result.content.endswith("hello from the server")


def test_uses_the_declared_charset(registry, server, local):
    assert _get(registry, f"{server}/latin1").content.endswith("café")


def test_html_is_reduced_to_its_visible_text(registry, server, local):
    content = _get(registry, f"{server}/page").content
    assert "Title: Status page" in content
    assert "All systems\nAPI: up\nQueue: ok & fast" in content
    for hidden in ("alert", "color: red", "enable js", "<p>"):
        assert hidden not in content


def test_reads_json(registry, server, local):
    assert _get(registry, f"{server}/json").content.endswith('{"status": "ok", "items": [1, 2]}')


def test_follows_redirects(registry, server, local):
    result = _get(registry, f"{server}/redirect?to=/text")
    assert result.ok and result.content.startswith(f"{server}/text (HTTP 200")


def test_long_responses_are_cut(registry, server, local, monkeypatch):
    _settings(monkeypatch, http_max_bytes=1000, http_max_chars=300)
    content = _get(registry, f"{server}/big").content
    assert content.endswith("a" * 300 + "\n[truncated]")
    assert "a" * 301 not in content


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/missing", "answered HTTP 404"),
        ("/binary", "is image/png, not text"),
        ("/loop", "more than 5 redirects"),
    ],
)
def test_unreadable_responses_are_errors(registry, server, local, path, expected):
    result = _get(registry, server + path)
    assert not result.ok and expected in result.content


def test_a_slow_server_times_out(registry, server, local, monkeypatch):
    _settings(monkeypatch, http_timeout_seconds="0.3")
    result = _get(registry, f"{server}/slow")
    assert not result.ok and result.content.startswith("timed out")


def test_a_server_that_trickles_bytes_hits_the_overall_deadline(
    registry, server, local, monkeypatch
):
    _settings(monkeypatch, http_timeout_seconds="1")
    start = time.monotonic()
    result = _get(registry, f"{server}/drip")
    assert not result.ok and "took longer than" in result.content
    assert time.monotonic() - start < 3  # not the 4 s the server would take


def test_an_unknown_charset_falls_back_to_utf8(registry, server, local):
    result = _get(registry, f"{server}/badcharset")
    assert result.ok and result.content.endswith("plain words")


@pytest.mark.parametrize(
    "location",
    ["http://[not-an-ip/x", "http://exa mple.com/", "http://example.com:99999/"],
)
def test_a_redirect_to_a_malformed_url_is_an_error_not_a_crash(
    registry, server, local, location
):
    result = _get(registry, f"{server}/redirect?to={location}")
    assert not result.ok  # a ToolResult, not an exception that fails the run


def test_connects_to_the_checked_address_and_keeps_the_host_name(
    registry, server, local, monkeypatch
):
    """The host is resolved once and the connection goes to that address (no second lookup a
    changed DNS answer could exploit), while the server still sees the original Host."""
    port = int(server.rsplit(":", 1)[1])
    lookups = []

    def fake_getaddrinfo(host, port_, *args, **kwargs):
        lookups.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port_))]

    monkeypatch.setattr(web.socket, "getaddrinfo", fake_getaddrinfo)
    result = _get(registry, f"http://status.example.test:{port}/host")
    assert result.ok and result.content.endswith(f"status.example.test:{port}")
    # The name is looked up once; the connection itself only "resolves" the IP literal.
    assert [h for h in lookups if h != "127.0.0.1"] == ["status.example.test"]


# -- refusals -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost:8000/runs",
        "http://[::1]/",
        "http://10.0.0.5/",
        "http://192.168.1.1/admin",
        "http://172.17.0.1/",
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata
        "http://0.0.0.0/",
        "http://[::ffff:127.0.0.1]/",  # IPv4 loopback dressed as IPv6
        "http://100.64.0.1/",  # carrier-grade NAT
    ],
)
def test_non_public_addresses_are_refused(registry, url):
    result = _get(registry, url)
    assert not result.ok and "non-public address" in result.content


def test_a_name_with_any_internal_address_is_refused(registry, monkeypatch):
    """A host that resolves to a public and an internal address is refused outright."""

    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.215.14", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", port)),
        ]

    monkeypatch.setattr(web.socket, "getaddrinfo", fake_getaddrinfo)
    result = _get(registry, "https://mixed.example.test/")
    assert not result.ok and "non-public address (10.1.2.3)" in result.content


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "ftp://example.com/x", "gopher://example.com/", "/relative/path", ""],
)
def test_only_absolute_http_urls_are_accepted(registry, url):
    result = _get(registry, url)
    assert not result.ok and result.content.startswith("Invalid input for http_get")


def test_credentials_in_the_url_are_refused(registry):
    result = _get(registry, "https://user:secret@example.com/")
    assert not result.ok and "user name or password" in result.content


def test_the_allow_list_limits_hosts(registry, monkeypatch):
    _settings(monkeypatch, http_allowed_hosts="example.com,docs.python.org")
    result = _get(registry, "https://evil.test/")
    assert not result.ok and "not an allowed host" in result.content
    assert web._host_allowed("api.example.com", "example.com")
    assert web._host_allowed("EXAMPLE.COM.", "example.com")
    assert not web._host_allowed("notexample.com", "example.com")
    assert not web._host_allowed("example.com.evil.test", "example.com")


def test_every_redirect_hop_is_checked(registry, server, local, monkeypatch):
    port = server.rsplit(":", 1)[1]
    _settings(monkeypatch, http_allowed_hosts="127.0.0.1")
    result = _get(registry, f"{server}/redirect?to=http://localhost:{port}/text")
    assert not result.ok and "localhost is not an allowed host" in result.content


def test_a_redirect_to_an_internal_address_is_refused(registry, server, monkeypatch):
    """Start from a 'public' name that points at the test server, then get redirected inward."""
    port = int(server.rsplit(":", 1)[1])
    real_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, port_, *args, **kwargs):
        if host == "public.example.test":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port_))]
        return real_getaddrinfo(host, port_, *args, **kwargs)

    monkeypatch.setattr(web.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(web, "_is_public", lambda address: address == "127.0.0.1")
    target = "http://169.254.169.254/latest/meta-data/"
    result = _get(registry, f"http://public.example.test:{port}/redirect?to={target}")
    assert not result.ok and "non-public address (169.254.169.254)" in result.content


def test_html_to_text_handles_broken_markup():
    assert web.html_to_text("<p>one<p>two</div><b>three") == "one\ntwo\nthree"
