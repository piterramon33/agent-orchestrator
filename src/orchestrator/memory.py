"""Long-term agent memory in Redis.

Two layers of persistence live in Redis:

1. **Step-to-step state** - the LangGraph `RedisSaver` checkpointer (see `wiring.py`) writes the
   full graph state after every node. Any worker can pick a run up from the last step, and a
   human-approval pause survives restarts.
2. **Cross-run memory** - this module. The reflect node stores short lessons ("the billing API
   needs ISO dates") under a namespace; the plan node reads them back on the next run.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

import redis


class MemoryStore(Protocol):
    def add_note(self, namespace: str, text: str) -> None: ...

    def recent_notes(self, namespace: str, limit: int = 10) -> list[str]: ...


class RedisMemory:
    MAX_NOTES = 200

    def __init__(self, client: redis.Redis, ttl_seconds: int = 7 * 24 * 3600) -> None:
        self.client = client
        self.ttl = ttl_seconds

    @classmethod
    def from_url(cls, url: str, ttl_seconds: int = 7 * 24 * 3600) -> RedisMemory:
        return cls(redis.Redis.from_url(url, decode_responses=True), ttl_seconds)

    @staticmethod
    def _key(namespace: str) -> str:
        return f"orch:memory:{namespace}"

    def add_note(self, namespace: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        key = self._key(namespace)
        pipe = self.client.pipeline()
        pipe.lrem(key, 0, text)  # no duplicates; re-adding moves it to the front
        pipe.lpush(key, text)
        pipe.ltrim(key, 0, self.MAX_NOTES - 1)
        pipe.expire(key, self.ttl)
        pipe.execute()

    def recent_notes(self, namespace: str, limit: int = 10) -> list[str]:
        return list(self.client.lrange(self._key(namespace), 0, limit - 1))


class InMemoryMemory:
    def __init__(self) -> None:
        self._notes: dict[str, list[str]] = defaultdict(list)

    def add_note(self, namespace: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        notes = self._notes[namespace]
        if text in notes:
            notes.remove(text)
        notes.insert(0, text)

    def recent_notes(self, namespace: str, limit: int = 10) -> list[str]:
        return self._notes[namespace][:limit]
