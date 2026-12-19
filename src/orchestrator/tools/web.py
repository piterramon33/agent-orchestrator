"""The http_get tool: read one web page or API response as text.

The agent runs next to Postgres, Redis and the API, so a URL is the easiest way for a hostile
page or prompt to point it at something internal. Every request therefore:

- accepts only http and https URLs, without user:password@;
- resolves the host once, refuses it unless every address it resolves to is public (no
  loopback, private, link-local, cloud-metadata or other reserved ranges), and then connects to
  that same address, so a DNS answer that changes between the check and the connection cannot
  slip an internal address in. TLS still checks the certificate against the host name;
- with ORCH_HTTP_ALLOWED_HOSTS set, reaches only those hosts (and their subdomains);
- follows at most five redirects, checking every hop the same way;
- reads at most ORCH_HTTP_MAX_BYTES and returns at most ORCH_HTTP_MAX_CHARS of text, with HTML
  reduced to its visible text.

ORCH_HTTP_ALLOW_PRIVATE turns the address check off, for tests and trusted internal setups.
The tool is registered as medium risk: it runs without approval, but a URL can carry data out
(a query string is enough), so set an allow-list when the agent can read anything sensitive.
"""

from __future__ import annotations

import ipaddress
import socket
import time
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx
from pydantic import Field, field_validator

from orchestrator.config import Settings
from orchestrator.tools.registry import ToolError, ToolInput

MAX_REDIRECTS = 5
USER_AGENT = "agent-orchestrator/0.1 (http_get tool)"
TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml+xml")
TEXT_SUFFIXES = ("+json", "+xml")


class HttpGetInput(ToolInput):
    url: str = Field(description="Absolute http:// or https:// URL to fetch.")

    @field_validator("url")
    @classmethod
    def _absolute_http(cls, value: str) -> str:
        value = value.strip()
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("must be an absolute http:// or https:// URL")
        if len(value) > 2048:
            raise ValueError("must be at most 2048 characters")
        return value


# --- address checks ----------------------------------------------------------------------------


def _host_allowed(host: str, allowed: str) -> bool:
    patterns = [h.strip().lower().lstrip(".") for h in allowed.split(",") if h.strip()]
    if not patterns:
        return True
    host = host.lower().rstrip(".")
    return any(host == p or host.endswith("." + p) for p in patterns)


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def resolve_public(host: str, port: int, allow_private: bool) -> str:
    """The address to connect to for `host`, or ToolError if it may not be reached."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise ToolError(f"could not resolve {host}") from exc
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    if not addresses:
        raise ToolError(f"could not resolve {host}")
    if not allow_private:
        blocked = [a for a in addresses if not _is_public(a)]
        if blocked:
            raise ToolError(
                f"refused: {host} resolves to a non-public address ({blocked[0]}); "
                "only public internet addresses can be fetched"
            )
    return addresses[0]


def _check_url(url: str, settings: Settings) -> tuple[httpx.URL, str]:
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise ToolError(f"refused: {url!r} is not a valid URL") from exc
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ToolError(f"refused: {url} is not an http(s) URL")
    if parts.username or parts.password:
        raise ToolError("refused: URLs with a user name or password are not allowed")
    host = parts.hostname
    if not _host_allowed(host, settings.http_allowed_hosts):
        raise ToolError(
            f"refused: {host} is not an allowed host (allowed: {settings.http_allowed_hosts})"
        )
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError as exc:
        raise ToolError(f"refused: {url} has an invalid port") from exc
    address = resolve_public(host, port, settings.http_allow_private)
    try:
        return httpx.URL(url), address
    except (httpx.InvalidURL, ValueError) as exc:
        raise ToolError(f"refused: {url!r} is not a valid URL") from exc


# --- fetching ----------------------------------------------------------------------------------


def http_get(url: str, settings: Settings) -> str:
    # Each network operation gets the timeout, and the whole fetch (redirects and reading the
    # body included) gets the same budget: a server that trickles bytes cannot hold a worker.
    timeout = httpx.Timeout(settings.http_timeout_seconds)
    deadline = time.monotonic() + settings.http_timeout_seconds
    with httpx.Client(timeout=timeout, follow_redirects=False, trust_env=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            _check_deadline(deadline, url, settings)
            target, address = _check_url(url, settings)
            try:
                request = client.build_request(
                    "GET",
                    target.copy_with(host=address),
                    headers={
                        "Host": target.netloc.decode("ascii"),
                        "User-Agent": USER_AGENT,
                        "Accept": "text/html, text/plain, application/json;q=0.9, */*;q=0.1",
                    },
                    extensions={"sni_hostname": target.raw_host.decode("ascii")},
                )
            except (httpx.InvalidURL, ValueError, UnicodeError) as exc:
                raise ToolError(f"refused: {url!r} is not a valid URL") from exc
            try:
                response = client.send(request, stream=True)
            except httpx.TimeoutException as exc:
                raise ToolError(f"timed out fetching {url}") from exc
            except httpx.HTTPError as exc:
                raise ToolError(f"could not fetch {url} ({type(exc).__name__})") from exc
            try:
                if response.is_redirect:
                    location = response.headers.get("location", "")
                    if not location:
                        raise ToolError(f"{url} redirected without a Location header")
                    try:
                        url = urljoin(url, location)
                    except ValueError as exc:
                        raise ToolError(f"{url} redirected to an invalid URL") from exc
                    continue
                return _read(url, response, settings, deadline)
            finally:
                response.close()
    raise ToolError(f"refused: more than {MAX_REDIRECTS} redirects")


def _check_deadline(deadline: float, url: str, settings: Settings) -> None:
    if time.monotonic() > deadline:
        raise ToolError(f"timed out: {url} took longer than {settings.http_timeout_seconds}s")


def _read(url: str, response: httpx.Response, settings: Settings, deadline: float) -> str:
    if response.status_code >= 400:
        raise ToolError(f"{url} answered HTTP {response.status_code}")
    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type and not (
        content_type.startswith(TEXT_TYPES) or content_type.endswith(TEXT_SUFFIXES)
    ):
        raise ToolError(f"{url} is {content_type}, not text; only text responses can be read")

    body = bytearray()
    truncated = False
    try:
        for chunk in response.iter_bytes():
            _check_deadline(deadline, url, settings)
            body.extend(chunk)
            if len(body) > settings.http_max_bytes:
                del body[settings.http_max_bytes :]
                truncated = True
                break
    except httpx.TimeoutException as exc:
        raise ToolError(f"timed out reading {url}") from exc
    except httpx.HTTPError as exc:
        raise ToolError(f"could not read {url} ({type(exc).__name__})") from exc

    try:
        text = bytes(body).decode(response.encoding or "utf-8", errors="replace")
    except LookupError:  # a charset Python does not know
        text = bytes(body).decode("utf-8", errors="replace")
    if content_type in {"text/html", "application/xhtml+xml"} or (
        not content_type and text.lstrip()[:15].lower().startswith(("<!doctype html", "<html"))
    ):
        text = html_to_text(text)
    if len(text) > settings.http_max_chars:
        text = text[: settings.http_max_chars]
        truncated = True
    header = f"{url} (HTTP {response.status_code}, {content_type or 'unknown type'})"
    note = "\n[truncated]" if truncated else ""
    return f"{header}\n\n{text}{note}"


# --- HTML to text ------------------------------------------------------------------------------

_SKIP = {"script", "style", "noscript", "template", "svg", "head"}
_BLOCK = {
    "p", "div", "section", "article", "header", "footer", "main", "aside", "nav", "br", "hr",
    "li", "ul", "ol", "table", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote",
}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title: list[str] = []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        elif tag in _SKIP:
            self._skip += 1
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag in _SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title.append(data)
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    text = "\n".join(line for line in lines if line)
    title = " ".join("".join(parser.title).split())
    return f"Title: {title}\n\n{text}" if title else text
