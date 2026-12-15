"""HTTP API. Creates runs, exposes the step log, and takes human approval decisions.

Every route except /health needs `Authorization: Bearer <token>` (see auth.py).

uvicorn orchestrator.api:app --reload
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from pydantic import AfterValidator, BaseModel, Field

from orchestrator.auth import AuthConfig, Principal, get_auth_config, get_principal, require
from orchestrator.db import RunStore
from orchestrator.hitl import ApprovalDecision
from orchestrator.runner import ACTIVE, cancel_run
from orchestrator.tools.registry import ToolRegistry

# --- dispatch (Celery in production, inline in tests) ------------------------------------------


class Dispatcher(Protocol):
    def start(self, run_id: str) -> None: ...

    def resume(self, run_id: str, decision: dict[str, Any]) -> None: ...

    def replay(self, run_id: str, from_step: int | None) -> None: ...


class CeleryDispatcher:
    def start(self, run_id: str) -> None:
        from orchestrator.worker import start_run

        start_run.delay(run_id)

    def resume(self, run_id: str, decision: dict[str, Any]) -> None:
        from orchestrator.worker import resume_run

        resume_run.delay(run_id, decision)

    def replay(self, run_id: str, from_step: int | None) -> None:
        from orchestrator.worker import replay_run

        replay_run.delay(run_id, from_step)


def get_dispatcher() -> Dispatcher:
    return CeleryDispatcher()


def get_store() -> RunStore:
    from orchestrator.wiring import get_store as _get

    return _get()


def get_registry() -> ToolRegistry:
    from orchestrator.wiring import get_registry as _get

    return _get()


# --- schemas -----------------------------------------------------------------------------------


def _as_utc(value: datetime) -> datetime:
    """SQLite hands back naive datetimes; they are UTC. Say so, or browsers read local time."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


UTCDatetime = Annotated[datetime, AfterValidator(_as_utc)]


class RunCreate(BaseModel):
    goal: str = Field(min_length=1, max_length=8000)
    memory_namespace: str = Field(default="default", max_length=128)


class RunOut(BaseModel):
    id: str
    goal: str
    memory_namespace: str
    status: str
    final_answer: str | None
    pending_approval: dict[str, Any] | None
    error: str | None
    created_at: UTCDatetime
    updated_at: UTCDatetime
    created_by: str | None = None
    approval_expires_at: UTCDatetime | None = None
    tokens_used: int = 0
    usage: dict[str, Any] | None = Field(
        default=None, description="Token counts per Claude model that served the run."
    )

    model_config = {"from_attributes": True}


class StepOut(BaseModel):
    seq: int
    node: str
    status: str
    input: dict[str, Any] | None
    output: dict[str, Any] | None
    error: str | None
    duration_ms: int | None
    checkpoint_id: str | None
    created_at: UTCDatetime

    model_config = {"from_attributes": True}


class ApprovalOut(BaseModel):
    tool_use_id: str
    tool: str
    tool_input: dict[str, Any] | None
    approved: bool
    reviewer: str
    comment: str
    edited_input: dict[str, Any] | None
    decided_at: UTCDatetime

    model_config = {"from_attributes": True}


class ApprovalBody(BaseModel):
    """A reviewer's decision. Who decided comes from the bearer token, not from this body."""

    approved: bool
    comment: str = Field(default="", max_length=4000)
    edited_input: dict[str, Any] | None = Field(
        default=None, description="Optional replacement arguments for the tool call."
    )


class ReplayRequest(BaseModel):
    from_step: int | None = Field(
        default=None,
        description="Step seq to fork from; omit to continue from the latest checkpoint.",
    )


# --- app ---------------------------------------------------------------------------------------

app = FastAPI(title="Agent Orchestrator", version="0.1.0")
api = APIRouter(dependencies=[Depends(get_principal)])  # everything here needs a token


def _run_or_404(store: RunStore, run_id: str):
    store.expire_overdue()
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"run {run_id} not found")
    return run


_REVIEW_PAGE = Path(__file__).with_name("static") / "review.html"
# The page renders goals and tool arguments written by users and the model: it only ever inserts
# them as text, and this policy blocks anything it does not load itself.
_REVIEW_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)


@app.get("/review", response_class=HTMLResponse, include_in_schema=False)
def review_page() -> HTMLResponse:
    """Reviewer UI. The page itself is public; every call it makes needs a bearer token."""
    return HTMLResponse(
        _REVIEW_PAGE.read_text(encoding="utf-8"),
        headers={
            "content-security-policy": _REVIEW_CSP,
            "x-content-type-options": "nosniff",
            "referrer-policy": "no-referrer",
            "cache-control": "no-store",
        },
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@api.get("/tools")
def list_tools(registry: ToolRegistry = Depends(get_registry)) -> list[dict[str, Any]]:
    return registry.describe()


@api.post("/runs", status_code=status.HTTP_202_ACCEPTED, response_model=RunOut)
def create_run(
    body: RunCreate,
    principal: Principal = Depends(require("submit")),
    store: RunStore = Depends(get_store),
    dispatcher: Dispatcher = Depends(get_dispatcher),
):
    run = store.create_run(body.goal, body.memory_namespace, created_by=principal.name)
    dispatcher.start(run.id)
    return store.get_run(run.id)


RunStatus = Literal[
    "queued",
    "running",
    "awaiting_approval",
    "completed",
    "max_iterations",
    "failed",
    "budget_exceeded",
    "expired",
    "cancelling",
    "cancelled",
]


@api.get("/runs", response_model=list[RunOut])
def list_runs(
    status_filter: RunStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    store: RunStore = Depends(get_store),
):
    """Runs, most recently updated first. `?status=awaiting_approval` is the review queue."""
    store.expire_overdue()
    return store.list_runs(status_filter, limit, offset)


@api.get("/runs/{run_id}", response_model=RunOut)
def get_run(run_id: str, store: RunStore = Depends(get_store)):
    return _run_or_404(store, run_id)


@api.get("/runs/{run_id}/steps", response_model=list[StepOut])
def get_steps(run_id: str, store: RunStore = Depends(get_store)):
    _run_or_404(store, run_id)
    return store.list_steps(run_id)


@api.get("/runs/{run_id}/approvals", response_model=list[ApprovalOut])
def get_approvals(run_id: str, store: RunStore = Depends(get_store)):
    _run_or_404(store, run_id)
    return store.list_approvals(run_id)


@api.post("/runs/{run_id}/approval", status_code=status.HTTP_202_ACCEPTED, response_model=RunOut)
def decide(
    run_id: str,
    body: ApprovalBody,
    principal: Principal = Depends(require("approve")),
    auth: AuthConfig = Depends(get_auth_config),
    store: RunStore = Depends(get_store),
    dispatcher: Dispatcher = Depends(get_dispatcher),
):
    run = _run_or_404(store, run_id)  # also expires overdue approvals
    if run.status != "awaiting_approval" or not run.pending_approval:
        raise HTTPException(status.HTTP_409_CONFLICT, f"run is {run.status}, not awaiting approval")
    if run.created_by == principal.name and not auth.allow_self_approval:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "you started this run, so someone else has to approve its actions",
        )
    expires = run.approval_expires_at
    if expires is not None:
        if expires.tzinfo is None:  # SQLite returns naive datetimes
            expires = expires.replace(tzinfo=UTC)
        if expires <= datetime.now(UTC):
            store.transition(
                run_id, {"awaiting_approval"}, status="expired", error="approval window expired"
            )
            raise HTTPException(status.HTTP_409_CONFLICT, "the approval window has expired")
    decision = ApprovalDecision(reviewer=principal.name, **body.model_dump())
    # Compare-and-set: of two simultaneous decisions only one is accepted.
    if not store.transition(run_id, {"awaiting_approval"}, status="queued"):
        current = store.get_run(run_id)
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"run is {current.status}, not awaiting approval"
        )
    # The tool_use_id ties the decision to this request: a stale task can't apply it elsewhere.
    tool_use_id = run.pending_approval.get("tool_use_id")
    dispatcher.resume(run_id, decision.model_dump() | {"tool_use_id": tool_use_id})
    return store.get_run(run_id)


@api.post("/runs/{run_id}/cancel", response_model=RunOut)
def cancel(
    run_id: str,
    principal: Principal = Depends(require("submit", "approve")),
    store: RunStore = Depends(get_store),
):
    """Cancel a run. A paused or queued run stops at once; a running one at its next step."""
    _run_or_404(store, run_id)
    try:
        cancel_run(store, run_id, by=principal.name)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return store.get_run(run_id)


@api.post("/runs/{run_id}/replay", status_code=status.HTTP_202_ACCEPTED, response_model=RunOut)
def replay(
    run_id: str,
    body: ReplayRequest,
    principal: Principal = Depends(require("submit")),
    store: RunStore = Depends(get_store),
    dispatcher: Dispatcher = Depends(get_dispatcher),
):
    run = _run_or_404(store, run_id)
    if run.status in ACTIVE | {"queued"}:
        raise HTTPException(status.HTTP_409_CONFLICT, f"run is {run.status}")
    if body.from_step is not None:
        step = store.get_step(run_id, body.from_step)
        if step is None or not step.checkpoint_id:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                f"step {body.from_step} has no checkpoint to replay from",
            )
    if not store.transition(run_id, {run.status}, status="queued"):
        raise HTTPException(status.HTTP_409_CONFLICT, "the run changed; try again")
    dispatcher.replay(run_id, body.from_step)
    return store.get_run(run_id)


app.include_router(api)
