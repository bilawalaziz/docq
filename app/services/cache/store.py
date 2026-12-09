from __future__ import annotations

import json
import re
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
    vector: list[float]
    payload: dict = field(default_factory=dict)
    created_at: float = 0.0


@dataclass(frozen=True)
class Candidate:
    entry_id: str
    similarity: float
    created_at: float
    payload: dict | None


class CacheStore(Protocol):
    """Backends raise on failure; SemanticCache decides that a failure is a miss."""

    async def nearest(
        self, namespace: str, vector: list[float], k: int
    ) -> list[Candidate]: ...

    async def add(
        self, namespace: str, entry: StoredEntry, max_entries: int, ttl_seconds: float
    ) -> None: ...

    async def invalidate(self, entry_id: str) -> bool: ...

    async def clear_namespace(self, namespace: str) -> int: ...

    async def clear(self) -> int: ...

    async def incr(self, counters: dict[str, float]) -> None: ...

    async def counters(self) -> dict[str, float]: ...

    async def ping(self) -> bool: ...


class MemoryCacheStore:
    """Process-local backend for tests and for running without Valkey."""

    def __init__(self):
        self._entries: dict[str, dict[str, StoredEntry]] = {}
        self._counters: dict[str, float] = {}

    async def nearest(
        self, namespace: str, vector: list[float], k: int
    ) -> list[Candidate]:
        import numpy as np

        entries = [
            e
            for e in self._entries.get(namespace, {}).values()
            if len(e.vector) == len(vector)
        ]
        if not entries:
            return []
        matrix = np.asarray([e.vector for e in entries], dtype="float32")
        # Both sides are unit vectors, so the dot product is the cosine.
        scores = matrix @ np.asarray(vector, dtype="float32")
        order = np.argsort(-scores)[:k]
        return [
            Candidate(
                entry_id=entries[i].entry_id,
                similarity=float(scores[i]),
                created_at=entries[i].created_at,
                payload=entries[i].payload,
            )
            for i in order
        ]

    async def add(
        self, namespace: str, entry: StoredEntry, max_entries: int, ttl_seconds: float
    ) -> None:
        bucket = self._entries.setdefault(namespace, {})
        bucket[entry.entry_id] = entry
        if max_entries > 0 and len(bucket) > max_entries:
            oldest = sorted(bucket.values(), key=lambda e: e.created_at)
            for stale in oldest[: len(bucket) - max_entries]:
                bucket.pop(stale.entry_id, None)

    async def invalidate(self, entry_id: str) -> bool:
        for bucket in self._entries.values():
            if bucket.pop(entry_id, None) is not None:
                return True
        return False

    async def clear_namespace(self, namespace: str) -> int:
        return len(self._entries.pop(namespace, {}))

    async def clear(self) -> int:
        removed = sum(len(bucket) for bucket in self._entries.values())
        self._entries.clear()
        return removed

    async def incr(self, counters: dict[str, float]) -> None:
        for name, amount in counters.items():
            self._counters[name] = self._counters.get(name, 0.0) + amount

    async def counters(self) -> dict[str, float]:
        return dict(self._counters)

    async def ping(self) -> bool:
        return True


class ValkeySearchCacheStore:
    """One hash per entry in a valkey-search HNSW index; a ZSET per namespace for the cap."""

    def __init__(self, url: str, index_name: str, dim: int, client=None):
        self._url = url
        self._client = client
        self.index_name = index_name
        self.dim = dim
        self._entry_prefix = f"{PREFIX}:{index_name}:e:"
        self._age_prefix = f"{PREFIX}:{index_name}:z:"
        self._index_ready = False

    def _connect(self):
        if self._client is None:
            from redis import asyncio as aioredis

            self._client = aioredis.from_url(self._url)
        return self._client

    async def ensure_index(self) -> None:
        if self._index_ready:
            return
        from redis.commands.search.field import NumericField, TagField, VectorField
        from redis.commands.search.index_definition import IndexDefinition, IndexType
        from redis.exceptions import ResponseError

        client = self._connect()
        existing = await client.execute_command("FT._LIST")
        names = {n.decode() if isinstance(n, bytes) else n for n in existing}
        if self.index_name not in names:
            try:
                await client.ft(self.index_name).create_index(
                    [
                        TagField("ns"),
                        NumericField("created"),
                        VectorField(
                            "embedding",
                            "HNSW",
                            {
                                "TYPE": "FLOAT32",
                                "DIM": self.dim,
                                "DISTANCE_METRIC": "COSINE",
                            },
                        ),
                    ],
                    definition=IndexDefinition(
                        prefix=[self._entry_prefix], index_type=IndexType.HASH
                    ),
                )
                logger.info(
                    "semantic cache index created", index=self.index_name, dim=self.dim
                )
            except ResponseError as exc:
                # Another worker created it between our check and our create.
                if "exist" not in str(exc).lower():
                    raise
        self._index_ready = True

    async def nearest(
        self, namespace: str, vector: list[float], k: int
    ) -> list[Candidate]:
        import numpy as np
        from redis.commands.search.query import Query

        await self.ensure_index()
        query = (
            Query(f"(@ns:{{{_tag(namespace)}}})=>[KNN {k} @embedding $vec AS dist]")
            .sort_by("dist")
            .return_fields("dist", "created", "data")
            .dialect(2)
        )
        result = await self._connect().ft(self.index_name).search(
            query,
            query_params={"vec": np.asarray(vector, dtype="float32").tobytes()},
        )
        candidates = []
        for doc in result.docs:
            # "data", not "payload": redis-py reserves that name on Document.
            payload = getattr(doc, "data", None)
            candidates.append(
                Candidate(
                    entry_id=doc.id.removeprefix(self._entry_prefix),
                    # valkey-search reports cosine distance, 1 - similarity.
                    similarity=1.0 - float(doc.dist),
                    created_at=float(getattr(doc, "created", 0) or 0),
                    payload=json.loads(payload) if payload else None,
                )
            )
        return candidates

    async def add(
        self, namespace: str, entry: StoredEntry, max_entries: int, ttl_seconds: float
    ) -> None:
        import numpy as np

        await self.ensure_index()
        client = self._connect()
        key = self._entry_prefix + entry.entry_id
        age_key = self._age_prefix + namespace
        pipe = client.pipeline(transaction=True)
        pipe.hset(
            key,
            mapping={
                "ns": namespace,
                "created": entry.created_at,
                "embedding": np.asarray(entry.vector, dtype="float32").tobytes(),
                "data": json.dumps(entry.payload),
            },
        )
        pipe.zadd(age_key, {entry.entry_id: entry.created_at})
        if ttl_seconds > 0:
            pipe.expire(key, int(ttl_seconds))
            pipe.expire(age_key, int(ttl_seconds))
            # Expired members must not count towards the cap.
            pipe.zremrangebyscore(age_key, "-inf", entry.created_at - ttl_seconds)
        await pipe.execute()

        if max_entries > 0:
            surplus = await client.zcard(age_key) - max_entries
            if surplus > 0:
                stale = [
                    m.decode() for m in await client.zrange(age_key, 0, surplus - 1)
                ]
                pipe = client.pipeline(transaction=True)
                pipe.delete(*[self._entry_prefix + s for s in stale])
                pipe.zrem(age_key, *stale)
                await pipe.execute()

    async def invalidate(self, entry_id: str) -> bool:
        client = self._connect()
        key = self._entry_prefix + entry_id
        namespace = await client.hget(key, "ns")
        if namespace is None:
            return False
        pipe = client.pipeline(transaction=True)
        pipe.delete(key)
        pipe.zrem(self._age_prefix + namespace.decode(), entry_id)
        await pipe.execute()
        return True

    async def clear_namespace(self, namespace: str) -> int:
        client = self._connect()
        age_key = self._age_prefix + namespace
        members = [m.decode() for m in await client.zrange(age_key, 0, -1)]
        if not members:
            await client.delete(age_key)
            return 0
        removed = await client.delete(*[self._entry_prefix + m for m in members])
        await client.delete(age_key)
        return int(removed)

    async def clear(self) -> int:
        """Every cache entry in every index; counters are kept."""
        client = self._connect()
        removed = 0
        async for key in client.scan_iter(match=f"{PREFIX}:*"):
            name = key.decode()
            if ":e:" in name:
                removed += await client.delete(key)
            elif ":z:" in name:
                await client.delete(key)
        return removed

    async def incr(self, counters: dict[str, float]) -> None:
        pipe = self._connect().pipeline()
        for name, amount in counters.items():
            pipe.hincrbyfloat(STATS_KEY, name, amount)
        await pipe.execute()

    async def counters(self) -> dict[str, float]:
        raw = await self._connect().hgetall(STATS_KEY)
        return {k.decode(): float(v) for k, v in raw.items()}

    async def ping(self) -> bool:
        return bool(await self._connect().ping())


def _tag(value: str) -> str:
    # TAG query syntax treats punctuation as operators.
    return re.sub(r"([^A-Za-z0-9_])", r"\\\1", value)


def now() -> float:
    return time.time()
