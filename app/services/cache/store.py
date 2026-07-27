"""Persistence for the semantic cache.

Two backends with the same surface: Redis, so every API worker and the Celery
worker share one cache, and an in-memory one for tests and single-process runs.

Vectors and payloads live in separate hashes on purpose. A lookup has to score
*every* candidate vector but will read at most one answer, so keeping the
answers out of that transfer is the difference between moving a few hundred
kilobytes per query and a few megabytes. Vectors are stored as raw float32
bytes rather than JSON — Redis values are binary-safe, and the same 384-vector
costs 1.5 KB packed against roughly 8 KB as a list of decimal literals.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Protocol

from app.core.logging import get_logger

logger = get_logger(__name__)

PREFIX = "docq:sc"
STATS_KEY = f"{PREFIX}:stats"

# Counter names, kept here so both backends and the reporting endpoint agree.
HITS = "hits"
MISSES = "misses"
TOKENS_AVOIDED = "tokens_avoided"
USD_AVOIDED = "usd_avoided"
PRICED_HITS = "priced_hits"


@dataclass
class StoredEntry:
    """One cached answer. ``vector`` is L2-normalised at write time."""

    entry_id: str
    vector: bytes
    payload: dict = field(default_factory=dict)
    created_at: float = 0.0


class CacheStore(Protocol):
    async def vectors(self, namespace: str) -> list[tuple[str, bytes, float]]: ...

    async def payload(self, namespace: str, entry_id: str) -> dict | None: ...

    async def add(
        self, namespace: str, entry: StoredEntry, max_entries: int
    ) -> None: ...

    async def incr(self, counters: dict[str, float]) -> None: ...

    async def counters(self) -> dict[str, float]: ...

    async def clear(self) -> int: ...


class MemoryCacheStore:
    """Process-local backend. Loses everything on restart, which is fine for
    tests and makes the cache a no-op across workers rather than a wrong one."""

    def __init__(self):
        self._entries: dict[str, dict[str, StoredEntry]] = {}
        self._counters: dict[str, float] = {}

    async def vectors(self, namespace: str) -> list[tuple[str, bytes, float]]:
        return [
            (e.entry_id, e.vector, e.created_at)
            for e in self._entries.get(namespace, {}).values()
        ]

    async def payload(self, namespace: str, entry_id: str) -> dict | None:
        entry = self._entries.get(namespace, {}).get(entry_id)
        return entry.payload if entry else None

    async def add(self, namespace: str, entry: StoredEntry, max_entries: int) -> None:
        bucket = self._entries.setdefault(namespace, {})
        bucket[entry.entry_id] = entry
        if max_entries > 0 and len(bucket) > max_entries:
            oldest = sorted(bucket.values(), key=lambda e: e.created_at)
            for stale in oldest[: len(bucket) - max_entries]:
                bucket.pop(stale.entry_id, None)

    async def incr(self, counters: dict[str, float]) -> None:
        for name, amount in counters.items():
            self._counters[name] = self._counters.get(name, 0.0) + amount

    async def counters(self) -> dict[str, float]:
        return dict(self._counters)

    async def clear(self) -> int:
        removed = sum(len(bucket) for bucket in self._entries.values())
        self._entries.clear()
        return removed


class RedisCacheStore:
    """Shared backend. Every method degrades to a miss on connection failure:
    a cache that raises is worse than no cache, since it converts a latency
    optimisation into an outage."""

    def __init__(self, url: str):
        self._url = url
        self._client = None

    def _connect(self):
        if self._client is None:
            from redis import asyncio as aioredis

            self._client = aioredis.from_url(self._url)
        return self._client

    def _keys(self, namespace: str) -> tuple[str, str, str]:
        return (
            f"{PREFIX}:v:{namespace}",
            f"{PREFIX}:p:{namespace}",
            f"{PREFIX}:z:{namespace}",
        )

    async def vectors(self, namespace: str) -> list[tuple[str, bytes, float]]:
        vkey, _, zkey = self._keys(namespace)
        try:
            client = self._connect()
            raw = await client.hgetall(vkey)
            if not raw:
                return []
            ages = await client.zrange(zkey, 0, -1, withscores=True)
            created = {member.decode(): score for member, score in ages}
            return [
                (
                    entry_id.decode(),
                    vector,
                    created.get(entry_id.decode(), 0.0),
                )
                for entry_id, vector in raw.items()
            ]
        except Exception as exc:
            logger.warning("semantic cache read failed", error=str(exc))
            return []

    async def payload(self, namespace: str, entry_id: str) -> dict | None:
        _, pkey, _ = self._keys(namespace)
        try:
            raw = await self._connect().hget(pkey, entry_id)
            return json.loads(raw) if raw else None
        except Exception as exc:
            logger.warning("semantic cache payload read failed", error=str(exc))
            return None

    async def add(self, namespace: str, entry: StoredEntry, max_entries: int) -> None:
        vkey, pkey, zkey = self._keys(namespace)
        try:
            client = self._connect()
            pipe = client.pipeline()
            pipe.hset(vkey, entry.entry_id, entry.vector)
            pipe.hset(pkey, entry.entry_id, json.dumps(entry.payload))
            pipe.zadd(zkey, {entry.entry_id: entry.created_at})
            await pipe.execute()

            if max_entries > 0:
                # Trim oldest-first. Done after the write so a full cache still
                # accepts the new entry rather than rejecting it.
                surplus = await client.zcard(zkey) - max_entries
                if surplus > 0:
                    stale = await client.zrange(zkey, 0, surplus - 1)
                    if stale:
                        pipe = client.pipeline()
                        pipe.hdel(vkey, *stale)
                        pipe.hdel(pkey, *stale)
                        pipe.zrem(zkey, *stale)
                        await pipe.execute()
        except Exception as exc:
            logger.warning("semantic cache write failed", error=str(exc))

    async def incr(self, counters: dict[str, float]) -> None:
        try:
            client = self._connect()
            pipe = client.pipeline()
            for name, amount in counters.items():
                pipe.hincrbyfloat(STATS_KEY, name, amount)
            await pipe.execute()
        except Exception as exc:
            logger.warning("semantic cache counter update failed", error=str(exc))

    async def counters(self) -> dict[str, float]:
        try:
            raw = await self._connect().hgetall(STATS_KEY)
            return {k.decode(): float(v) for k, v in raw.items()}
        except Exception as exc:
            logger.warning("semantic cache counter read failed", error=str(exc))
            return {}

    async def clear(self) -> int:
        try:
            client = self._connect()
            removed = 0
            async for key in client.scan_iter(match=f"{PREFIX}:v:*"):
                removed += await client.hlen(key)
            async for key in client.scan_iter(match=f"{PREFIX}:*"):
                if key.decode() != STATS_KEY:
                    await client.delete(key)
            return removed
        except Exception as exc:
            logger.warning("semantic cache clear failed", error=str(exc))
            return 0


def now() -> float:
    return time.time()
