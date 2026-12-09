from __future__ import annotations

import asyncio
import hashlib
import inspect
import math
import time
import uuid
from dataclasses import dataclass

from app.core import metrics
from app.core.logging import get_logger
from app.services.cache.store import (
    HITS,
    MISSES,
    PRICED_HITS,
    TOKENS_AVOIDED,
    USD_AVOIDED,
    CacheStore,
    StoredEntry,
    now,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class CacheHit:
    answer: str
    sources: list[dict]
    similarity: float
    age_seconds: float
    question: str
    tokens_avoided: int
    usd_avoided: float | None
    cost_basis: str
    entry_id: str = ""

    def as_dict(self) -> dict:
        return {
            "status": "hit",
            "similarity": self.similarity,
            "age_seconds": self.age_seconds,
            "matched_question": self.question,
            "tokens_avoided": self.tokens_avoided,
            "usd_avoided": self.usd_avoided,
            "cost_basis": self.cost_basis,
            "entry_id": self.entry_id,
        }


@dataclass(frozen=True)
class Lookup:
    status: str  # "hit", "miss" or "bypass"
    hit: CacheHit | None = None
    similarity: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class Prepared:
    namespace: str
    vector: list[float]


def namespace_for(
    model: str,
    prompt_fingerprint: str,
    top_k: int,
    document_ids: list[str] | None,
    embedding_model: str = "",
    corpus_version: int | None = None,
    scope: str = "shared",
) -> str:
    """Everything that changes the answer for a given question.

    Document ids are sorted so the same filter expressed in a different order
    is the same namespace, and hashed rather than concatenated so the key stays
    a fixed length however many documents were selected. Uploaded documents
    never change, so only an unfiltered question depends on the library
    version. ``scope`` is where per-user or per-tenant isolation goes once
    documents have owners; today every user sees the same library.
    """
    documents = "|".join(sorted(document_ids or [])) or "all"
    version = (
        f"v{corpus_version}" if corpus_version is not None and not document_ids else ""
    )
    material = (
        f"{scope}|{embedding_model}|{model}|{prompt_fingerprint}|{top_k}"
        f"|{documents}|{version}"
    )
    return hashlib.sha256(material.encode()).hexdigest()[:32]


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


class SemanticCache:
    """Cosine-similarity answer cache.

    ``embed`` is injected rather than imported so tests do not load a
    sentence-transformer, and so the cache never becomes the thing that decides
    which embedding model the application uses. Every failure here turns into
    a miss or a bypass: the cache is an optimisation, never a dependency.
    """

    def __init__(
        self,
        store: CacheStore,
        embed,
        threshold: float = 0.95,
        ttl_seconds: float = 3600.0,
        max_entries: int = 200,
        embedding_model: str = "",
        corpus_version=None,
        candidates: int = 3,
    ):
        self.store = store
        self.embed = embed
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.embedding_model = embedding_model
        self.corpus_version = corpus_version
        # Extra candidates cover entries expiring between search and read.
        self.candidates = candidates

    async def prepare(
        self,
        question: str,
        model: str,
        prompt_fingerprint: str,
        top_k: int,
        document_ids: list[str] | None,
    ) -> Prepared | None:
        """Namespace and query vector for one request, or None to bypass."""
        version = None
        if not document_ids and self.corpus_version is not None:
            try:
                version = await self.corpus_version()
            except Exception as exc:
                # Without the version a hit could predate the latest upload.
                return self._bypass("corpus_version_unavailable", "version", exc)
        try:
            vector = await self.embed_query(question)
        except Exception as exc:
            return self._bypass("embedding_failed", "embed", exc)
        namespace = namespace_for(
            model,
            prompt_fingerprint,
            top_k,
            document_ids,
            self.embedding_model,
            version,
        )
        return Prepared(namespace=namespace, vector=vector)

    async def embed_query(self, question: str) -> list[float]:
        start = time.perf_counter()
        if inspect.iscoroutinefunction(self.embed):
            result = await self.embed(question)
        else:
            # Encoding blocks, so keep it off the event loop.
            result = await asyncio.to_thread(self.embed, question)
        metrics.CACHE_EMBEDDING_SECONDS.observe(time.perf_counter() - start)
        return _normalize(list(result))

    async def search(
        self,
        namespace: str,
        question: str,
        vector: list[float] | None = None,
        count: bool = True,
    ) -> Lookup:
        if vector is None:
            try:
                vector = await self.embed_query(question)
            except Exception as exc:
                self._bypass("embedding_failed", "embed", exc)
                return Lookup(status="bypass", reason="embedding_failed")

        start = time.perf_counter()
        try:
            candidates = await self.store.nearest(namespace, vector, self.candidates)
        except Exception as exc:
            self._bypass("lookup_failed", "lookup", exc)
            return Lookup(status="bypass", reason="lookup_failed")
        finally:
            metrics.CACHE_LOOKUP_SECONDS.observe(time.perf_counter() - start)

        current = now()
        fresh = [
            c
            for c in candidates
            if c.payload is not None
            and (self.ttl_seconds <= 0 or current - c.created_at <= self.ttl_seconds)
        ]
        best = max(fresh, key=lambda c: c.similarity, default=None)
        best_similarity = best.similarity if best else None
        if best is None or best.similarity < self.threshold:
            if count:
                await self._count({MISSES: 1})
                metrics.record_lookup(hit=False)
            logger.info(
                "semantic cache miss",
                similarity=best_similarity,
                threshold=self.threshold,
                lookup_ms=round((time.perf_counter() - start) * 1000, 2),
            )
            return Lookup(status="miss", similarity=best_similarity)

        payload = best.payload
        usd = payload.get("usd_avoided")
        tokens = int(payload.get("tokens_avoided", 0) or 0)
        counters = {HITS: 1, TOKENS_AVOIDED: tokens}
        if usd is not None:
            counters[USD_AVOIDED] = float(usd)
            counters[PRICED_HITS] = 1
        if count:
            await self._count(counters)
            metrics.record_lookup(hit=True)
        logger.info(
            "semantic cache hit",
            similarity=best.similarity,
            threshold=self.threshold,
            lookup_ms=round((time.perf_counter() - start) * 1000, 2),
        )

        hit = CacheHit(
            answer=payload.get("answer", ""),
            sources=payload.get("sources", []),
            similarity=best.similarity,
            age_seconds=max(0.0, current - best.created_at),
            question=payload.get("question", ""),
            tokens_avoided=tokens,
            usd_avoided=usd,
            cost_basis=payload.get("cost_basis", "unknown"),
            entry_id=best.entry_id,
        )
        return Lookup(status="hit", hit=hit, similarity=best.similarity)

    async def lookup(
        self, namespace: str, question: str, vector: list[float] | None = None
    ) -> CacheHit | None:
        return (await self.search(namespace, question, vector)).hit

    async def remember(
        self,
        namespace: str,
        question: str,
        answer: str,
        sources: list[dict],
        tokens: int,
        usd: float | None,
        cost_basis: str,
        vector: list[float] | None = None,
    ) -> None:
        """Record an answer so a later paraphrase can reuse it.

        ``tokens`` and ``usd`` are what this generation actually cost; they are
        what a future hit will report as avoided. Storing them per entry rather
        than assuming a flat rate keeps the saving honest when the model or its
        pricing changes mid-cache.
        """
        if not answer.strip():
            return
        start = time.perf_counter()
        try:
            if vector is None:
                vector = await self.embed_query(question)
            await self.store.add(
                namespace,
                StoredEntry(
                    entry_id=uuid.uuid4().hex,
                    vector=vector,
                    payload={
                        "question": question,
                        "answer": answer,
                        "sources": sources,
                        "tokens_avoided": tokens,
                        "usd_avoided": usd,
                        "cost_basis": cost_basis,
                    },
                    created_at=now(),
                ),
                self.max_entries,
                self.ttl_seconds,
            )
        except Exception as exc:
            metrics.CACHE_ERRORS.labels(operation="write").inc()
            logger.warning("semantic cache write failed", error=_describe(exc))
        finally:
            metrics.CACHE_WRITE_SECONDS.observe(time.perf_counter() - start)

    async def invalidate(self, entry_id: str) -> bool:
        return await self.store.invalidate(entry_id)

    async def clear_namespace(self, namespace: str) -> int:
        return await self.store.clear_namespace(namespace)

    async def health_check(self) -> bool:
        try:
            return await self.store.ping()
        except Exception as exc:
            logger.warning("semantic cache unreachable", error=_describe(exc))
            return False

    async def summary(self) -> dict:
        try:
            counters = await self.store.counters()
        except Exception as exc:
            metrics.CACHE_ERRORS.labels(operation="counters").inc()
            logger.warning("semantic cache counter read failed", error=_describe(exc))
            counters = {}
        hits = int(counters.get(HITS, 0))
        misses = int(counters.get(MISSES, 0))
        lookups = hits + misses
        priced_hits = int(counters.get(PRICED_HITS, 0))
        return {
            "hits": hits,
            "misses": misses,
            "lookups": lookups,
            "hit_rate": (hits / lookups) if lookups else None,
            "tokens_avoided": int(counters.get(TOKENS_AVOIDED, 0)),
            "usd_avoided": round(float(counters.get(USD_AVOIDED, 0.0)), 6),
            # Hits on locally-hosted or unpriced generations save tokens and
            # latency but no money, so the dollar figure covers only the hits it
            # can actually account for.
            "priced_hits": priced_hits,
            "unpriced_hits": hits - priced_hits,
            "threshold": self.threshold,
            "ttl_seconds": self.ttl_seconds,
        }

    async def clear(self) -> int:
        try:
            return await self.store.clear()
        except Exception as exc:
            metrics.CACHE_ERRORS.labels(operation="clear").inc()
            logger.warning("semantic cache clear failed", error=_describe(exc))
            return 0

    async def _count(self, counters: dict[str, float]) -> None:
        try:
            await self.store.incr(counters)
        except Exception as exc:
            metrics.CACHE_ERRORS.labels(operation="counters").inc()
            logger.warning("semantic cache counter update failed", error=_describe(exc))

    def _bypass(self, reason: str, operation: str, exc: Exception) -> None:
        metrics.CACHE_ERRORS.labels(operation=operation).inc()
        metrics.CACHE_BYPASSES.labels(reason=reason).inc()
        logger.warning("semantic cache bypassed", reason=reason, error=_describe(exc))
        return None


def _describe(exc: Exception) -> str:
    # Type and message only: store errors never carry the question or answer.
    return f"{type(exc).__name__}: {exc}"[:300]
