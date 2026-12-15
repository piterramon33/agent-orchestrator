"""Postgres persistence: runs, the per-node step log, and the approval audit trail.

The step log is what makes a failed run debuggable: one row per node execution with the
input it saw, the update it produced (or the traceback), how long it took, and the LangGraph
checkpoint written right after it - the id you pass to replay.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    func,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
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
        Base.metadata.create_all(self.engine)

    # -- runs ---------------------------------------------------------------------------------

    def create_run(self, goal: str, memory_namespace: str = "default") -> Run:
        run = Run(id=str(uuid.uuid4()), goal=goal, memory_namespace=memory_namespace)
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
        self, run_id: str, request: dict[str, Any], decision: dict[str, Any]
    ) -> None:
        with self.Session.begin() as s:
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
                )
            )

    def list_approvals(self, run_id: str) -> list[Approval]:
        with self.Session() as s:
            return list(
                s.scalars(select(Approval).where(Approval.run_id == run_id).order_by(Approval.id))
            )
