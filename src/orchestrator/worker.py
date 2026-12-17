"""Celery worker: runs graph segments off the request path.

Each task runs the graph until it finishes, fails, or pauses for approval - it never waits on a
human, so a paused run holds no worker. Start it with:

    celery -A orchestrator.worker worker --loglevel=info

Delivery is at-least-once: a task is acknowledged only after it returns. If the pool process
running it dies, the task is requeued at once and the runner continues the run from its last
checkpoint. If the whole worker is killed, the Redis broker re-delivers the task after
`visibility_timeout` (about 70 minutes by default), which is set well above the task time limit
so that a long run still in progress is never handed to a second worker; the re-delivered task
continues the run. A task that hits its hard time limit is acknowledged and not retried; the API
marks such a run failed once the re-delivery window has passed (see config.task_limits).
"""

from __future__ import annotations

import logging
from typing import Any

from celery import Celery
from celery.signals import setup_logging

from orchestrator import logs
from orchestrator.config import get_settings, task_limits

log = logging.getLogger(__name__)

_settings = get_settings()


_limits = task_limits(_settings.task_time_limit_seconds)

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
