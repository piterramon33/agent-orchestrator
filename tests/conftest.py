from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from orchestrator.config import get_settings
from orchestrator.db import RunStore
from orchestrator.graph import Plan, Reflection, build_graph
from orchestrator.llm import ScriptedLLM
from orchestrator.memory import InMemoryMemory
from orchestrator.runner import Orchestrator
from orchestrator.tools import default_registry

TOOL_DEFAULTS = {
    "ORCH_EMAIL_MODE": "outbox",
    "ORCH_EMAIL_ALLOWED_DOMAINS": "",
    "ORCH_SMTP_HOST": "",
    "ORCH_SMTP_PORT": "587",
    "ORCH_SMTP_SECURITY": "starttls",
    "ORCH_SMTP_USERNAME": "",
    "ORCH_SMTP_PASSWORD": "",
    "ORCH_SMTP_FROM": "",
    "ORCH_HTTP_ALLOWED_HOSTS": "",
    "ORCH_HTTP_ALLOW_PRIVATE": "false",
    "ORCH_HTTP_TIMEOUT_SECONDS": "15",
    "ORCH_HTTP_MAX_BYTES": "2000000",
    "ORCH_HTTP_MAX_CHARS": "20000",
    "ORCH_MAX_FILE_BYTES": "1000000",
}


@pytest.fixture(autouse=True)
def _workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("ORCH_WORKSPACE_DIR", str(tmp_path / "workspace"))
    # Environment variables win over .env, so whatever a developer's .env says, tests never
    # send real email or reach the network unless a test asks for it.
    for name, value in TOOL_DEFAULTS.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def registry():
    return default_registry()


@pytest.fixture
def store(tmp_path):
    return RunStore.from_url(f"sqlite:///{tmp_path / 'test.db'}")


@pytest.fixture
def memory():
    return InMemoryMemory()


@pytest.fixture
def llm():
    return ScriptedLLM()


@pytest.fixture
def make_orchestrator(llm, registry, memory, store):
    def _make(checkpointer=None, max_iterations: int = 12) -> Orchestrator:
        graph = build_graph(
            llm=llm,
            registry=registry,
            memory=memory,
            step_log=store,
            checkpointer=checkpointer or InMemorySaver(),
        )
        return Orchestrator(graph, store, max_iterations=max_iterations)

    return _make


# -- response builders --------------------------------------------------------------------------


def plan(*steps: str) -> object:
    return ScriptedLLM.structured(Plan(rationale="test", steps=list(steps)))


def reflect(decision: str, *, complete: bool = True, answer: str = "", note: str = "") -> object:
    return ScriptedLLM.structured(
        Reflection(
            assessment=f"assessment-{decision}",
            step_complete=complete,
            decision=decision,
            final_answer=answer,
            memory_note=note,
        )
    )
