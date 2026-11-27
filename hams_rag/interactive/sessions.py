"""Self-hosted session memory: Valkey (Redis protocol) in production, in-memory for tests.

Each session is one JSON value under ``sess:{id}`` with a sliding TTL. A per-session lock
serializes concurrent requests for the same session, so two tabs cannot interleave turns.
"""
from __future__ import annotations

import asyncio
import json
import secrets
import time
from contextlib import asynccontextmanager
from typing import Protocol

from ..config import SessionConfig


def new_session_id() -> str:
    return "sess_" + secrets.token_hex(4)


class SessionStore(Protocol):
    async def create(self) -> str: ...
    async def get(self, session_id: str) -> dict | None: ...
    async def save(self, session_id: str, data: dict) -> None: ...
    async def delete(self, session_id: str) -> bool: ...
    def lock(self, session_id: str): ...


def _empty(session_id: str) -> dict:
    return {"session_id": session_id, "created_at": time.time(), "turns": []}


class InMemorySessionStore:
    def __init__(self, cfg: SessionConfig):
        self.cfg = cfg
        self._data: dict[str, tuple[float, dict]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def create(self) -> str:
        sid = new_session_id()
        await self.save(sid, _empty(sid))
        return sid

    async def get(self, session_id: str) -> dict | None:
        item = self._data.get(session_id)
        if item is None or time.monotonic() > item[0]:
            self._data.pop(session_id, None)
            return None
        return json.loads(json.dumps(item[1]))  # defensive copy

    async def save(self, session_id: str, data: dict) -> None:
        data["turns"] = data["turns"][-self.cfg.max_turns:]
        self._data[session_id] = (time.monotonic() + self.cfg.ttl_s, data)

    async def delete(self, session_id: str) -> bool:
        return self._data.pop(session_id, None) is not None

    @asynccontextmanager
    async def lock(self, session_id: str):
        lk = self._locks.setdefault(session_id, asyncio.Lock())
        async with lk:
            yield


class ValkeySessionStore:
    def __init__(self, cfg: SessionConfig):
        import redis.asyncio as aioredis

        self.cfg = cfg
        self._r = aioredis.from_url(cfg.url, decode_responses=True)

    @staticmethod
    def _key(session_id: str) -> str:
        return f"sess:{session_id}"

    async def create(self) -> str:
        sid = new_session_id()
        await self.save(sid, _empty(sid))
        return sid

    async def get(self, session_id: str) -> dict | None:
        raw = await self._r.get(self._key(session_id))
        return json.loads(raw) if raw else None

    async def save(self, session_id: str, data: dict) -> None:
        data["turns"] = data["turns"][-self.cfg.max_turns:]
        await self._r.set(self._key(session_id), json.dumps(data, ensure_ascii=False), ex=self.cfg.ttl_s)

    async def delete(self, session_id: str) -> bool:
        return bool(await self._r.delete(self._key(session_id)))

    @asynccontextmanager
    async def lock(self, session_id: str):
        lk = self._r.lock(f"lock:{session_id}", timeout=self.cfg.lock_ttl_s, blocking_timeout=self.cfg.lock_ttl_s)
        async with lk:
            yield

    async def ping(self) -> bool:
        return bool(await self._r.ping())


def build_session_store(cfg: SessionConfig) -> SessionStore:
    return ValkeySessionStore(cfg) if cfg.backend == "valkey" else InMemorySessionStore(cfg)
