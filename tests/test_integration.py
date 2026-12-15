"""Against live Redis 8 + Postgres. Run with: docker compose run --rm test"""

import os
import uuid

import pytest
from conftest import plan, reflect

from orchestrator.db import RunStore
from orchestrator.graph import build_graph
from orchestrator.llm import ScriptedLLM
from orchestrator.memory import RedisMemory
from orchestrator.runner import Orchestrator

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("ORCH_INTEGRATION") != "1", reason="set ORCH_INTEGRATION=1"),
]


def _build(llm, registry, store, memory):
    from orchestrator.wiring import redis_checkpointer

    graph = build_graph(
        llm=llm,
        registry=registry,
        memory=memory,
        step_log=store,
        checkpointer=redis_checkpointer(os.environ["ORCH_REDIS_URL"]),
    )
    return Orchestrator(graph, store)


def test_postgres_schema_matches_the_models():
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from orchestrator.db import Base

    store = RunStore.from_url(os.environ["ORCH_DATABASE_URL"])  # runs the migrations
    with store.engine.connect() as conn:
        assert compare_metadata(MigrationContext.configure(conn), Base.metadata) == []


def test_pause_survives_a_new_process_and_resumes_from_redis(registry):
    store = RunStore.from_url(os.environ["ORCH_DATABASE_URL"])
    memory = RedisMemory.from_url(os.environ["ORCH_REDIS_URL"])
    namespace = f"it-{uuid.uuid4()}"

    llm_a = ScriptedLLM().push(
        plan("email the summary"),
        ScriptedLLM.tool_call(
            "send_email", {"to": "x@example.com", "subject": "s", "body": "b"}, "tu_1"
        ),
    )
    run = store.create_run("email the summary", namespace)
    outcome = _build(llm_a, registry, store, memory).start(run.id)
    assert outcome.status == "awaiting_approval"

    # A brand-new orchestrator (as in a different Celery worker) resumes from Redis state.
    llm_b = ScriptedLLM().push(reflect("finish", answer="sent", note="ops prefers short subjects"))
    resumed = _build(llm_b, registry, store, memory).resume(run.id, {"approved": True})
    assert resumed.status == "completed"
    assert memory.recent_notes(namespace) == ["ops prefers short subjects"]

    steps = store.list_steps(run.id)
    assert [s.node for s in steps] == ["plan", "act", "approve", "approve", "execute", "reflect"]
    assert all(s.checkpoint_id for s in steps if s.status == "ok")
