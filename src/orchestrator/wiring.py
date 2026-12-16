"""Builds the production object graph: Claude + tool registry + Redis + Postgres."""

from __future__ import annotations

import atexit
import contextlib
from functools import lru_cache

import anthropic

from orchestrator.config import Settings, get_settings
from orchestrator.db import RunStore
from orchestrator.graph import build_graph
from orchestrator.hitl import ApprovalPolicy
from orchestrator.llm import ClaudeLLM
from orchestrator.memory import RedisMemory
from orchestrator.notify import WebhookNotifier
from orchestrator.runner import Orchestrator
from orchestrator.tools import default_registry

_exit_stack = contextlib.ExitStack()
atexit.register(_exit_stack.close)


def redis_checkpointer(url: str):
    """LangGraph's Redis checkpointer (needs Redis 8+, which bundles the JSON/Search modules)."""
    from langgraph.checkpoint.redis import RedisSaver

    saver = _exit_stack.enter_context(RedisSaver.from_conn_string(url))
    saver.setup()
    return saver


@lru_cache
def get_store() -> RunStore:
    return RunStore.from_url(get_settings().database_dsn)


@lru_cache
def get_registry():
    return default_registry()


@lru_cache
def get_orchestrator() -> Orchestrator:
    """One per process (API or Celery worker)."""
    settings: Settings = get_settings()
    registry = get_registry()
    store = get_store()
    graph = build_graph(
        llm=ClaudeLLM(
            settings.model,
            settings.effort,
            settings.max_tokens,
            # From a secret file in production; otherwise the SDK reads ANTHROPIC_API_KEY.
            client=anthropic.Anthropic(api_key=settings.anthropic_api_key or None),
        ),
        registry=registry,
        memory=RedisMemory.from_url(settings.redis_url, settings.memory_ttl_seconds),
        policy=ApprovalPolicy(registry),
        step_log=store,
        checkpointer=redis_checkpointer(settings.redis_url),
        token_budget=settings.run_token_budget,
    )
    notifier = None
    if settings.approval_webhook_url:
        notifier = WebhookNotifier(
            settings.approval_webhook_url,
            secret=settings.approval_webhook_secret,
            base_url=settings.public_base_url,
        )
    return Orchestrator(
        graph,
        store,
        settings.max_iterations,
        notifier=notifier,
        approval_ttl_seconds=settings.approval_ttl_seconds,
    )
