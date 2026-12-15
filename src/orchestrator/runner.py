"""Drives the graph for one run and keeps the Postgres run record in sync.

A run's LangGraph `thread_id` is its run id, so every checkpoint for the run lives under it in
Redis. The runner never blocks waiting for a human: when the graph pauses at the approval node
it records the request, marks the run `awaiting_approval` and returns. `resume()` - triggered by
the API, in a fresh Celery task - continues from the same checkpoint.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from langgraph.types import Command

from orchestrator.db import RunStore
from orchestrator.graph import initial_state
from orchestrator.hitl import ApprovalDecision
from orchestrator.notify import Notifier

log = logging.getLogger(__name__)

TERMINAL = {"completed", "max_iterations", "failed"}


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
    ) -> None:
        self.graph = graph
        self.store = store
        self.max_iterations = max_iterations
        self.notifier = notifier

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
        state = initial_state(run_id, run.goal, run.memory_namespace, self.max_iterations)
        return self._drive(run_id, state, self.config(run_id))

    def resume(self, run_id: str, decision: dict[str, Any]) -> RunOutcome:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        if not run.pending_approval:
            raise ValueError(f"run {run_id} is not waiting for approval")
        checked = ApprovalDecision.model_validate(decision).model_dump()
        self.store.record_approval(run_id, run.pending_approval, checked)
        self.store.update_run(run_id, pending_approval=None)
        return self._drive(run_id, Command(resume=checked), self.config(run_id))

    def replay(self, run_id: str, from_step: int | None = None) -> RunOutcome:
        """Re-execute a run from a logged step.

        * `from_step=None` - continue from the latest checkpoint. For a run that failed, this
          retries the node that raised (with the state it had), which is the usual way to
          recover after fixing a bug or an outage.
        * `from_step=n`    - fork from the checkpoint written right after step n; every node
          after it runs again. Interrupts that were already answered on that checkpoint reuse
          the recorded decision.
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
        self.store.record_step(
            run_id,
            "replay",
            "marker",
            input={"from_step": from_step, "checkpoint_id": checkpoint_id},
        )
        self.store.update_run(run_id, error=None, final_answer=None, pending_approval=None)
        return self._drive(run_id, None, self.config(run_id, checkpoint_id))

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
        self.store.update_run(run_id, status="running", error=None)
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
        except Exception as exc:  # the step log already holds the traceback
            log.exception("run %s failed", run_id)
            message = f"{type(exc).__name__}: {exc}"
            self.store.update_run(run_id, status="failed", error=message)
            return RunOutcome(run_id, "failed", error=message)

        snapshot = self.graph.get_state(thread_config)
        interrupts = [i for task in snapshot.tasks for i in task.interrupts]
        if interrupts:
            request = interrupts[0].value
            self.store.update_run(run_id, status="awaiting_approval", pending_approval=request)
            self._notify(run_id, request)
            return RunOutcome(run_id, "awaiting_approval", pending_approval=request)

        values = snapshot.values
        status = values.get("status", "completed")
        if status not in TERMINAL:
            status = "completed"
        self.store.update_run(run_id, status=status, final_answer=values.get("final_answer"))
        return RunOutcome(run_id, status, final_answer=values.get("final_answer"))

    def _notify(self, run_id: str, request: dict[str, Any]) -> None:
        if self.notifier is None:
            return
        try:
            run = self.store.get_run(run_id)
            self.notifier.approval_requested(run_id, run.goal if run else "", request)
        except Exception:  # a notification must never fail the run
            log.exception("approval notification for run %s failed", run_id)
