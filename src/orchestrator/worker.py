"""Celery worker: runs graph segments off the request path.

Each task runs the graph until it finishes, fails, or pauses for approval - it never waits on a
human, so a paused run holds no worker. Start it with:

    celery -A orchestrator.worker worker --loglevel=info
"""

from __future__ import annotations

from typing import Any

from celery import Celery

from orchestrator.config import get_settings

_settings = get_settings()

celery_app = Celery(
    "orchestrator",
    broker=_settings.celery_broker_url,
    backend=_settings.celery_result_backend,
)
celery_app.conf.update(
    task_acks_late=True,  # a crashed worker's run is redelivered...
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,  # ...and long agent runs are not hoarded by one worker
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
)


def _outcome(result) -> dict[str, Any]:
    return {
        "run_id": result.run_id,
        "status": result.status,
        "final_answer": result.final_answer,
        "error": result.error,
    }


@celery_app.task(name="orchestrator.start_run")
def start_run(run_id: str) -> dict[str, Any]:
    from orchestrator.wiring import get_orchestrator

    return _outcome(get_orchestrator().start(run_id))


@celery_app.task(name="orchestrator.resume_run")
def resume_run(run_id: str, decision: dict[str, Any]) -> dict[str, Any]:
    from orchestrator.wiring import get_orchestrator

    return _outcome(get_orchestrator().resume(run_id, decision))


@celery_app.task(name="orchestrator.replay_run")
def replay_run(run_id: str, from_step: int | None = None) -> dict[str, Any]:
    from orchestrator.wiring import get_orchestrator

    return _outcome(get_orchestrator().replay(run_id, from_step))
