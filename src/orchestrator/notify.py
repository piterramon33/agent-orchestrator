"""Tell someone when a run is waiting for approval.

The runner calls `Notifier.approval_requested` right after a run pauses. `WebhookNotifier` POSTs a
JSON event to ORCH_APPROVAL_WEBHOOK_URL. When ORCH_APPROVAL_WEBHOOK_SECRET is set, each request
carries `X-Orchestrator-Signature: sha256=<hex>`, an HMAC-SHA256 of the raw body, so the receiver
can check that the event came from this server.

A notification must never break a run: failures are logged and swallowed. The run is already
safely paused in Postgres and visible at GET /runs?status=awaiting_approval either way.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

log = logging.getLogger(__name__)

SIGNATURE_HEADER = "X-Orchestrator-Signature"
EVENT_HEADER = "X-Orchestrator-Event"


class Notifier(Protocol):
    def approval_requested(self, run_id: str, goal: str, request: dict[str, Any]) -> None: ...


def approval_event(
    run_id: str, goal: str, request: dict[str, Any], base_url: str = ""
) -> dict[str, Any]:
    base = base_url.rstrip("/")
    return {
        "event": "approval_requested",
        "sent_at": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "goal": goal,
        "tool": request.get("tool"),
        "risk": request.get("risk"),
        "input": request.get("input"),
        "rationale": request.get("rationale", ""),
        "review_url": f"{base}/review#{run_id}" if base else None,
        "approve_endpoint": f"{base}/runs/{run_id}/approval" if base else None,
    }


def sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


class WebhookNotifier:
    def __init__(
        self,
        url: str,
        secret: str = "",
        base_url: str = "",
        timeout: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url = url
        self.secret = secret
        self.base_url = base_url
        self.timeout = timeout
        self.transport = transport

    def approval_requested(self, run_id: str, goal: str, request: dict[str, Any]) -> None:
        event = approval_event(run_id, goal, request, self.base_url)
        body = json.dumps(event, separators=(",", ":"), default=str).encode()
        headers = {"content-type": "application/json", EVENT_HEADER: event["event"]}
        if self.secret:
            headers[SIGNATURE_HEADER] = sign(body, self.secret)
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                resp = client.post(self.url, content=body, headers=headers)
            if resp.status_code >= 400:
                log.warning("approval webhook for run %s got HTTP %s", run_id, resp.status_code)
        except httpx.HTTPError as exc:
            log.warning("approval webhook for run %s failed: %s", run_id, exc)
