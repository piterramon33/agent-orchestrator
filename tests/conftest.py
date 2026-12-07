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


@pytest.fixture(autouse=True)
def _workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("ORCH_WORKSPACE_DIR", str(tmp_path / "workspace"))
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
