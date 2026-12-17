"""Postgres persistence: runs, the per-node step log, and the approval audit trail.

The step log is what makes a failed run debuggable: one row per node execution with the
input it saw, the update it produced (or the traceback), how long it took, and the LangGraph
checkpoint written right after it - the id you pass to replay.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

JSONType = JSON().with_variant(JSONB(), "postgresql")


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    goal: Mapped[str] = mapped_column(Text)
    memory_namespace: Mapped[str] = mapped_column(String(128), default="default")
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    final_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    pending_approval: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )
    # added in migration 0002
    created_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    approval_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # {model: {"input_tokens": n, "output_tokens": n, "cache_read_input_tokens": n, ...}}
    usage: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    # added in migration 0003: when the pending approval was requested (for wait-time metrics)
    approval_requested_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    @property
    def tokens_used(self) -> int:
        return total_tokens(self.usage)


class Step(Base):
    __tablename__ = "steps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    node: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))  # ok | error | interrupted | marker
    input: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    output: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    checkpoint_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Approval(Base):
    __tablename__ = "approvals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    tool_use_id: Mapped[str] = mapped_column(String(128))
    tool: Mapped[str] = mapped_column(String(128))
    tool_input: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    approved: Mapped[bool]
    reviewer: Mapped[str] = mapped_column(String(128))
    comment: Mapped[str] = mapped_column(Text, default="")
    edited_input: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    # added in migration 0003; empty for decisions recorded before it
    requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ToolExecution(Base):
    """Ledger of approval-gated tool calls, so a crash or a retry never runs one twice."""

    __tablename__ = "tool_executions"
    __table_args__ = (
        UniqueConstraint("run_id", "tool_use_id", name="uq_tool_executions_run_id_tool_use_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    tool_use_id: Mapped[str] = mapped_column(String(128))
    tool: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16))  # started | done
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def total_tokens(usage: dict[str, Any] | None) -> int:
    """Every token billed for the run, across models (cache reads included)."""
    return sum(
        int(counts.get(field) or 0) for counts in (usage or {}).values() for field in USAGE_FIELDS
    )


# A cache read costs about a tenth of a normal input token, so the budget counts it that way.
CACHE_READ_WEIGHT_DIVISOR = 10


def budget_tokens(usage: dict[str, Any] | None) -> int:
    """What the run's token budget is measured in: all tokens, cache reads at a tenth."""
    total = 0
    for counts in (usage or {}).values():
        for field in USAGE_FIELDS:
            n = int(counts.get(field) or 0)
            total += n // CACHE_READ_WEIGHT_DIVISOR if field == "cache_read_input_tokens" else n
    return total


def make_engine(url: str) -> Engine:
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs = {"connect_args": {"check_same_thread": False}}
    return create_engine(url, **kwargs)


class RunStore:
    """Repository over runs / steps / approvals. Also the graph's step logger."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.Session = sessionmaker(engine, expire_on_commit=False)

    @classmethod
    def from_url(cls, url: str, create: bool = True) -> RunStore:
        store = cls(make_engine(url))
        if create:
            store.create_schema()
        return store

    def create_schema(self) -> None:
        """Postgres goes through the migrations; SQLite (tests, the demo) is built directly."""
        if self.engine.dialect.name == "sqlite":
            Base.metadata.create_all(self.engine)
        else:
            from orchestrator.migrate import migrate

            migrate(self.engine)

    # -- runs ---------------------------------------------------------------------------------

    def create_run(
        self, goal: str, memory_namespace: str = "default", created_by: str | None = None
    ) -> Run:
        run = Run(
            id=str(uuid.uuid4()),
            goal=goal,
            memory_namespace=memory_namespace,
            created_by=created_by,
        )
        with self.Session.begin() as s:
            s.add(run)
        return run

    def get_run(self, run_id: str) -> Run | None:
        with self.Session() as s:
            return s.get(Run, run_id)

    def list_runs(self, status: str | None = None, limit: int = 50, offset: int = 0) -> list[Run]:
        query = select(Run).order_by(Run.updated_at.desc(), Run.id).limit(limit).offset(offset)
        if status is not None:
            query = query.where(Run.status == status)
        with self.Session() as s:
            return list(s.scalars(query))

    def transition(self, run_id: str, allowed: Iterable[str], **fields: Any) -> bool:
        """Atomically update a run only if its status is one of `allowed`.

        Every status change goes through here, so two workers, or a worker and an API call,
        can never both win: e.g. two simultaneous approvals queue one resume, and a run that
        was cancelled is not flipped back to running by a worker that finishes late.
        """
        allowed = list(allowed)
        stmt = (
            update(Run)
            .where(Run.id == run_id, Run.status.in_(allowed))
            .values(**fields, updated_at=_now())
        )
        with self.Session.begin() as s:
            return s.execute(stmt).rowcount == 1

    def expire_overdue(self, now: datetime | None = None) -> int:
        """Expire runs whose approval window has passed. Returns how many it expired."""
        now = now or _now()
        stmt = (
            update(Run)
            .where(
                Run.status == "awaiting_approval",
                Run.approval_expires_at.is_not(None),
                Run.approval_expires_at <= now,
            )
            .values(status="expired", error="approval window expired", updated_at=now)
        )
        with self.Session.begin() as s:
            return s.execute(stmt).rowcount

    def fail_abandoned(self, quiet_seconds: int, now: datetime | None = None) -> int:
        """Settle runs that no task is working on any more. Returns how many it settled.

        A task moves its run to `running` when it starts and updates it on every Claude call, and
        no task runs longer than its hard time limit. A run still `running` (or `cancelling`)
        after `quiet_seconds` without an update therefore lost its task: the worker was killed,
        or the task hit its hard limit. It becomes `failed` (`cancelled` if a cancel was asked
        for); `replay` continues it from its last checkpoint.
        """
        now = now or _now()
        cutoff = now - timedelta(seconds=quiet_seconds)
        message = (
            "the task running this run stopped without finishing (worker stopped or task time "
            "limit reached); replay continues it from its last checkpoint"
        )
        settle = {"running": ("failed", message), "cancelling": ("cancelled", None)}
        settled = 0
        with self.Session.begin() as s:
            for current, (new_status, error) in settle.items():
                values: dict[str, Any] = {"status": new_status, "updated_at": now}
                if error:
                    values["error"] = error
                stmt = (
                    update(Run)
                    .where(Run.status == current, Run.updated_at < cutoff)
                    .values(**values)
                )
                settled += s.execute(stmt).rowcount
        return settled

    def add_usage(self, run_id: str, model: str, usage: dict[str, Any]) -> int:
        """Add one Claude call's token counts to the run; returns the run's new total."""
        with self.Session.begin() as s:
            run = s.get(Run, run_id, with_for_update=True)
            if run is None:
                return 0
            totals = {m: dict(c) for m, c in (run.usage or {}).items()}
            counts = totals.setdefault(model or "unknown", {})
            for field in USAGE_FIELDS:
                counts[field] = int(counts.get(field) or 0) + int(usage.get(field) or 0)
            run.usage = totals
            return total_tokens(totals)

    def tokens_used(self, run_id: str) -> int:
        run = self.get_run(run_id)
        return run.tokens_used if run else 0

    def budget_used(self, run_id: str) -> int:
        run = self.get_run(run_id)
        return budget_tokens(run.usage) if run else 0

    # -- tool execution ledger ----------------------------------------------------------------

    def begin_tool_execution(
        self, run_id: str, tool_use_id: str, tool: str
    ) -> tuple[str, dict[str, Any] | None]:
        """Claim a tool call before running it.

        Returns ("new", None) the first time; ("done", result) if it already ran; ("started",
        None) if an earlier attempt claimed it but never recorded a result (outcome unknown).
        """
        try:
            with self.Session.begin() as s:
                s.add(
                    ToolExecution(
                        run_id=run_id, tool_use_id=tool_use_id, tool=tool, status="started"
                    )
                )
            return "new", None
        except IntegrityError:
            with self.Session() as s:
                row = s.scalars(
                    select(ToolExecution).where(
                        ToolExecution.run_id == run_id, ToolExecution.tool_use_id == tool_use_id
                    )
                ).one()
                return row.status, row.result

    def finish_tool_execution(self, run_id: str, tool_use_id: str, result: dict[str, Any]) -> None:
        with self.Session.begin() as s:
            row = s.scalars(
                select(ToolExecution).where(
                    ToolExecution.run_id == run_id, ToolExecution.tool_use_id == tool_use_id
                )
            ).one()
            row.status = "done"
            row.result = result
            row.finished_at = _now()

    def update_run(self, run_id: str, **fields: Any) -> None:
        with self.Session.begin() as s:
            run = s.get(Run, run_id)
            if run is None:
                raise KeyError(run_id)
            for k, v in fields.items():
                setattr(run, k, v)

    # -- step log -----------------------------------------------------------------------------

    def record_step(
        self,
        run_id: str,
        node: str,
        status: str,
        *,
        input: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
        error: str | None = None,
        duration_ms: int | None = None,
        checkpoint_id: str | None = None,
    ) -> int:
        with self.Session.begin() as s:
            last = s.scalar(select(func.max(Step.seq)).where(Step.run_id == run_id)) or 0
            step = Step(
                run_id=run_id,
                seq=last + 1,
                node=node,
                status=status,
                input=input,
                output=output,
                error=error,
                duration_ms=duration_ms,
                checkpoint_id=checkpoint_id,
            )
            s.add(step)
            s.flush()
            return step.seq

    def attach_checkpoint(self, run_id: str, node: str, checkpoint_id: str) -> None:
        """Stamp the checkpoint written after `node` onto that node's latest step row."""
        with self.Session.begin() as s:
            step = s.scalars(
                select(Step)
                .where(Step.run_id == run_id, Step.node == node, Step.checkpoint_id.is_(None))
                .order_by(Step.seq.desc())
                .limit(1)
            ).first()
            if step is not None:
                step.checkpoint_id = checkpoint_id

    def list_steps(self, run_id: str) -> list[Step]:
        with self.Session() as s:
            return list(s.scalars(select(Step).where(Step.run_id == run_id).order_by(Step.seq)))

    def get_step(self, run_id: str, seq: int) -> Step | None:
        with self.Session() as s:
            return s.scalars(select(Step).where(Step.run_id == run_id, Step.seq == seq)).first()

    # -- approvals ----------------------------------------------------------------------------

    def record_approval(
        self,
        run_id: str,
        request: dict[str, Any],
        decision: dict[str, Any],
        requested_at: datetime | None = None,
    ) -> bool:
        """Record a decision once per tool call; a retried task does not record it twice."""
        with self.Session.begin() as s:
            seen = s.scalar(
                select(func.count())
                .select_from(Approval)
                .where(Approval.run_id == run_id, Approval.tool_use_id == request["tool_use_id"])
            )
            if seen:
                return False
            s.add(
                Approval(
                    run_id=run_id,
                    tool_use_id=request["tool_use_id"],
                    tool=request["tool"],
                    tool_input=request.get("input"),
                    approved=decision["approved"],
                    reviewer=decision.get("reviewer", "anonymous"),
                    comment=decision.get("comment", ""),
                    edited_input=decision.get("edited_input"),
                    requested_at=requested_at,
                )
            )
        return True

    def list_approvals(self, run_id: str) -> list[Approval]:
        with self.Session() as s:
            return list(
                s.scalars(select(Approval).where(Approval.run_id == run_id).order_by(Approval.id))
            )
