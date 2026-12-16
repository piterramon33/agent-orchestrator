"""Celery worker: runs graph segments off the request path.

Each task runs the graph until it finishes, fails, or pauses for approval - it never waits on a
human, so a paused run holds no worker. Start it with:

    celery -A orchestrator.worker worker --loglevel=info

Delivery is at-least-once: a task is acknowledged only after it returns, so a worker that dies
mid-run has its task delivered again, and the runner picks the run up from its last checkpoint.
The Redis broker also re-delivers any task left unacknowledged for `visibility_timeout`, so that
timeout is set well above the task time limit: otherwise a long run still in progress would be
handed to a second worker.
"""

from __future__ import annotations

import logging
from typing import Any

from celery import Celery
from celery.signals import setup_logging

from orchestrator import logs
from orchestrator.config import get_settings

log = logging.getLogger(__name__)

_settings = get_settings()


def broker_timeouts(time_limit_seconds: int) -> dict[str, int]:
    """Soft limit (the run is marked failed), hard limit (the process is killed), and how long
    the broker waits before re-delivering an unacknowledged task. A task can sit reserved behind
    a running one for up to a full time limit before it starts, hence twice the hard limit."""
    soft = max(60, time_limit_seconds)
    hard = soft + 60
    return {"soft": soft, "hard": hard, "visibility": 2 * hard + 300}


_limits = broker_timeouts(_settings.task_time_limit_seconds)

celery_app = Celery(
    "orchestrator",
    broker=_settings.celery_broker_url,
    backend=_settings.celery_result_backend,
)
celery_app.conf.update(
    task_acks_late=True,  # a crashed worker's run is redelivered...
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,  # ...and long agent runs are not hoarded by one worker
    task_soft_time_limit=_limits["soft"],
    task_time_limit=_limits["hard"],
    broker_transport_options={"visibility_timeout": _limits["visibility"]},
    # Nothing reads task results (run state lives in Postgres), so don't store or log them.
    task_ignore_result=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
)


@setup_logging.connect
def _configure_logging(**_: Any) -> None:
    """Connecting this signal stops Celery from installing its own log handlers."""
    logs.configure(_settings.log_format, _settings.log_level)


def _run(action: str, run_id: str, call) -> dict[str, Any]:
    with logs.bind(run_id=run_id, task=action):
        outcome = call()
        log.info(
            "task finished",
            extra={"event": f"task.{action}", "status": outcome.status},
        )
        return {"run_id": outcome.run_id, "status": outcome.status}


@celery_app.task(name="orchestrator.start_run")
def start_run(run_id: str) -> dict[str, Any]:
    from orchestrator.wiring import get_orchestrator

    return _run("start", run_id, lambda: get_orchestrator().start(run_id))


@celery_app.task(name="orchestrator.resume_run")
def resume_run(run_id: str, decision: dict[str, Any]) -> dict[str, Any]:
    from orchestrator.wiring import get_orchestrator

    return _run("resume", run_id, lambda: get_orchestrator().resume(run_id, decision))


@celery_app.task(name="orchestrator.replay_run")
def replay_run(run_id: str, from_step: int | None = None) -> dict[str, Any]:
    from orchestrator.wiring import get_orchestrator

    return _run("replay", run_id, lambda: get_orchestrator().replay(run_id, from_step))
