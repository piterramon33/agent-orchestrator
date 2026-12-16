"""Drives the graph for one run and keeps the Postgres run record in sync.

A run's LangGraph `thread_id` is its run id, so every checkpoint for the run lives under it in
Redis. The runner never blocks waiting for a human: when the graph pauses at the approval node
it records the request, marks the run `awaiting_approval` and returns. `resume()` - triggered by
the API, in a fresh Celery task - continues from the same checkpoint.

Every status change is a compare-and-set (`RunStore.transition`), so a late worker never
overwrites a cancellation or an expiry. Entry points are safe to run again: Celery redelivers a
task whose worker died (acks_late), and the retry continues from the latest checkpoint instead
of starting over.

Run statuses:
    queued -> running -> awaiting_approval -> queued -> running -> ... -> completed
    plus: max_iterations, failed, budget_exceeded, expired (approval window passed),
          cancelling (cancel requested while a worker is mid-run) -> cancelled
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from langgraph.types import Command

from orchestrator.db import RunStore
from orchestrator.graph import BudgetExceeded, initial_state
from orchestrator.hitl import ApprovalDecision
from orchestrator.notify import Notifier

log = logging.getLogger(__name__)

TERMINAL = {"completed", "max_iterations", "failed", "budget_exceeded", "cancelled", "expired"}
ACTIVE = {"running", "cancelling"}
ALL_STATUSES = TERMINAL | ACTIVE | {"queued", "awaiting_approval"}
# A task may (re)enter a run that is queued, or one left `running` by a worker that died.
ENTERABLE = {"queued", "running"}


def cancel_run(store: RunStore, run_id: str, by: str = "") -> str:
    """Cancel a run; returns its new status. Needs only the database, not a worker.

    A queued or paused run is cancelled at once. A run a worker is executing becomes
    `cancelling` and stops at the next step boundary (the step in flight finishes first).
    """
    reason = f"cancelled by {by}" if by else "cancelled"
    if store.transition(run_id, {"queued", "awaiting_approval"}, status="cancelled", error=reason):
        store.record_step(run_id, "cancel", "marker", input={"by": by})
        return "cancelled"
    if store.transition(run_id, {"running"}, status="cancelling", error=reason):
        return "cancelling"
    run = store.get_run(run_id)
    if run is None:
        raise KeyError(run_id)
    if run.status == "cancelling":
        return "cancelling"
    raise ValueError(f"run is {run.status} and cannot be cancelled")


@dataclass
class RunOutcome:
    run_id: str
    status: str
    final_answer: str | None = None
    pending_approval: dict[str, Any] | None = None
    error: str | None = None


class Orchestrator:
    def __init__(
        self,
        graph: Any,
        store: RunStore,
        max_iterations: int = 12,
        notifier: Notifier | None = None,
        approval_ttl_seconds: int = 0,
    ) -> None:
        self.graph = graph
        self.store = store
        self.max_iterations = max_iterations
        self.notifier = notifier
        self.approval_ttl_seconds = approval_ttl_seconds

    @staticmethod
    def config(run_id: str, checkpoint_id: str | None = None) -> dict[str, Any]:
        configurable: dict[str, Any] = {"thread_id": run_id}
        if checkpoint_id:
            configurable["checkpoint_ns"] = ""
            configurable["checkpoint_id"] = checkpoint_id
        return {"configurable": configurable}

    # -- entry points ---------------------------------------------------------------------------

    def start(self, run_id: str) -> RunOutcome:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        if not self.store.transition(run_id, ENTERABLE, status="running", error=None):
            # Cancelled, or another task already moved it on (e.g. a redelivered task).
            log.info(
                "start ignored: run is %s",
                run.status,
                extra={"event": "run.start_ignored", "status": run.status},
            )
            return self._current(run_id)
        if self._has_checkpoint(run_id):
            graph_input = None  # a retried task: carry on from the latest checkpoint
            log.info("run continues from its checkpoint", extra={"event": "run.restarted"})
        else:
            log.info("run started", extra={"event": "run.started"})
            graph_input = initial_state(run_id, run.goal, run.memory_namespace, self.max_iterations)
        return self._drive(run_id, graph_input, self.config(run_id))

    def resume(self, run_id: str, decision: dict[str, Any]) -> RunOutcome:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        if run.status not in {"awaiting_approval"} | ENTERABLE:
            if run.status in TERMINAL:
                return self._current(run_id)  # expired or cancelled while the task was queued
            raise ValueError(f"run {run_id} is {run.status}, not waiting for approval")
        request = run.pending_approval or self._pending_interrupt(run_id)
        if request is None and (
            run.status == "awaiting_approval" or not self._has_checkpoint(run_id)
        ):
            # Nothing to answer and nothing to continue from: this run never paused.
            raise ValueError(f"run {run_id} is not waiting for approval")
        if not self._decision_is_current(run_id, request, decision.get("tool_use_id")):
            # A redelivered task for an earlier approval: the run has paused again since, for
            # another tool call. Applying this decision there would approve the wrong action.
            log.warning(
                "ignoring a stale decision",
                extra={"event": "approval.stale", "run_id": run_id},
            )
            return self._current(run_id)
        checked = ApprovalDecision.model_validate(decision).model_dump()
        if not self.store.transition(
            run_id,
            {"awaiting_approval"} | ENTERABLE,
            status="running",
            pending_approval=None,
            approval_expires_at=None,
            approval_requested_at=None,
            error=None,
        ):
            return self._current(run_id)
        if request is not None:
            # Once, even on a retry.
            if self.store.record_approval(
                run_id, request, checked, requested_at=run.approval_requested_at
            ):
                log.info(
                    "approval decided",
                    extra={
                        "event": "approval.decided",
                        "run_id": run_id,
                        "tool": request.get("tool"),
                        "approved": checked["approved"],
                        "reviewer": checked["reviewer"],
                    },
                )
        # A retry after the decision was already applied has no interrupt left to answer.
        graph_input = Command(resume=checked) if self._pending_interrupt(run_id) else None
        return self._drive(run_id, graph_input, self.config(run_id))

    def replay(self, run_id: str, from_step: int | None = None) -> RunOutcome:
        """Re-execute a run from a logged step.

        * `from_step=None` - continue from the latest checkpoint. For a run that failed, this
          retries the node that raised (with the state it had), which is the usual way to
          recover after fixing a bug or an outage.
        * `from_step=n`    - fork from the checkpoint written right after step n; every node
          after it runs again. Interrupts that were already answered on that checkpoint reuse
          the recorded decision, and approved tool calls that already ran are not repeated:
          their recorded result is reused (see the tool ledger in graph.py).
        """
        if self.store.get_run(run_id) is None:
            raise KeyError(run_id)
        checkpoint_id = None
        if from_step is not None:
            step = self.store.get_step(run_id, from_step)
            if step is None or not step.checkpoint_id:
                raise ValueError(
                    f"step {from_step} of run {run_id} has no checkpoint to replay from"
                )
            checkpoint_id = step.checkpoint_id
        if not self.store.transition(
            run_id,
            ALL_STATUSES - ACTIVE,
            status="running",
            error=None,
            final_answer=None,
            pending_approval=None,
            approval_expires_at=None,
            approval_requested_at=None,
        ):
            return self._current(run_id)
        log.info("run replayed", extra={"event": "run.replayed", "run_id": run_id})
        self.store.record_step(
            run_id,
            "replay",
            "marker",
            input={"from_step": from_step, "checkpoint_id": checkpoint_id},
        )
        return self._drive(run_id, None, self.config(run_id, checkpoint_id))

    def cancel(self, run_id: str, by: str = "") -> RunOutcome:
        cancel_run(self.store, run_id, by)
        return self._current(run_id)

    def history(self, run_id: str) -> list[dict[str, Any]]:
        """Checkpoint timeline from Redis (newest first): what replay can fork from."""
        return [
            {
                "checkpoint_id": snap.config["configurable"]["checkpoint_id"],
                "next": list(snap.next),
                "step": snap.metadata.get("step"),
                "status": snap.values.get("status"),
                "current_step": snap.values.get("current_step"),
                "created_at": snap.created_at,
            }
            for snap in self.graph.get_state_history(self.config(run_id))
        ]

    # -- core loop ------------------------------------------------------------------------------

    def _drive(self, run_id: str, graph_input: Any, config: dict[str, Any]) -> RunOutcome:
        thread_config = self.config(run_id)
        try:
            for chunk in self.graph.stream(
                graph_input, config, stream_mode="updates", durability="sync"
            ):
                for node in chunk:
                    if node.startswith("__"):
                        continue
                    latest = self.graph.get_state(thread_config)
                    self.store.attach_checkpoint(
                        run_id, node, latest.config["configurable"]["checkpoint_id"]
                    )
                if self._cancel_requested(run_id):
                    return self._finish_cancel(run_id)
        except BudgetExceeded as exc:
            message = str(exc)
            if self.store.transition(run_id, {"running"}, status="budget_exceeded", error=message):
                self._log_finished(run_id, "budget_exceeded")
                return RunOutcome(run_id, "budget_exceeded", error=message)
            return self._settle_after_cancel(run_id)
        except Exception as exc:  # the step log already holds the traceback
            log.exception("run failed", extra={"event": "run.error", "run_id": run_id})
            message = f"{type(exc).__name__}: {exc}"
            if self.store.transition(run_id, {"running"}, status="failed", error=message):
                self._log_finished(run_id, "failed")
                return RunOutcome(run_id, "failed", error=message)
            return self._settle_after_cancel(run_id)

        snapshot = self.graph.get_state(thread_config)
        interrupts = [i for task in snapshot.tasks for i in task.interrupts]
        if interrupts:
            request = interrupts[0].value
            now = datetime.now(UTC)
            expires = None
            if self.approval_ttl_seconds > 0:
                expires = now + timedelta(seconds=self.approval_ttl_seconds)
            if not self.store.transition(
                run_id,
                {"running"},
                status="awaiting_approval",
                pending_approval=request,
                approval_expires_at=expires,
                approval_requested_at=now,
            ):
                return self._settle_after_cancel(run_id)
            log.info(
                "run paused for approval",
                extra={"event": "run.paused", "run_id": run_id, "tool": request.get("tool")},
            )
            self._notify(run_id, request)
            return RunOutcome(run_id, "awaiting_approval", pending_approval=request)

        values = snapshot.values
        status = values.get("status", "completed")
        if status not in TERMINAL:
            status = "completed"
        answer = values.get("final_answer")
        if not self.store.transition(run_id, {"running"}, status=status, final_answer=answer):
            return self._settle_after_cancel(run_id)
        self._log_finished(run_id, status)
        return RunOutcome(run_id, status, final_answer=answer)

    # -- helpers --------------------------------------------------------------------------------

    def _log_finished(self, run_id: str, status: str) -> None:
        run = self.store.get_run(run_id)
        log.info(
            "run %s",
            status,
            extra={
                "event": "run.finished",
                "run_id": run_id,
                "status": status,
                "tokens_used": run.tokens_used if run else None,
            },
        )

    def _current(self, run_id: str) -> RunOutcome:
        run = self.store.get_run(run_id)
        return RunOutcome(run_id, run.status, run.final_answer, run.pending_approval, run.error)

    def _has_checkpoint(self, run_id: str) -> bool:
        return bool(self.graph.get_state(self.config(run_id)).values)

    def _pending_interrupt(self, run_id: str) -> dict[str, Any] | None:
        snapshot = self.graph.get_state(self.config(run_id))
        interrupts = [i for task in snapshot.tasks for i in task.interrupts]
        return interrupts[0].value if interrupts else None

    def _decision_is_current(
        self, run_id: str, request: dict[str, Any] | None, expected: str | None
    ) -> bool:
        """Is the decision (made for tool call `expected`) for what the run is waiting on?

        Decisions from the API carry the tool_use_id they answer; direct calls may leave it out.
        With no request pending, a retried task is still current only if its decision is the
        last one recorded (it was applied before the worker died).
        """
        if not expected:
            return True
        if request is not None:
            return request.get("tool_use_id") == expected
        approvals = self.store.list_approvals(run_id)
        return bool(approvals) and approvals[-1].tool_use_id == expected

    def _cancel_requested(self, run_id: str) -> bool:
        run = self.store.get_run(run_id)
        return run is not None and run.status in {"cancelling", "cancelled"}

    def _finish_cancel(self, run_id: str) -> RunOutcome:
        if self.store.transition(run_id, {"cancelling"}, status="cancelled"):
            self.store.record_step(run_id, "cancel", "marker", input={"stopped": "between steps"})
            self._log_finished(run_id, "cancelled")
        return self._current(run_id)

    def _settle_after_cancel(self, run_id: str) -> RunOutcome:
        """The run left `running` under us: the only way is a cancel request."""
        if self._cancel_requested(run_id):
            return self._finish_cancel(run_id)
        return self._current(run_id)

    def _notify(self, run_id: str, request: dict[str, Any]) -> None:
        if self.notifier is None:
            return
        try:
            run = self.store.get_run(run_id)
            self.notifier.approval_requested(run_id, run.goal if run else "", request)
        except Exception:  # a notification must never fail the run
            log.exception(
                "approval notification failed",
                extra={"event": "notify.error", "run_id": run_id},
            )
