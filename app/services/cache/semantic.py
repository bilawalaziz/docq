"""Answer reuse by meaning rather than by exact string.

An exact-match cache on the question text almost never fires in a document Q&A
product: "what is the parental leave policy" and "how much parental leave do I
get" are the same request and share no useful key. Embedding the question and
matching on cosine similarity catches those, and a hit skips retrieval *and*
generation — the whole billed part of the request.

The risk runs the other way from a normal cache. A wrong hit does not return
stale data, it returns a confidently-worded answer to a question nobody asked,
and the user has no way to tell. Three things hold that down:

* A high default threshold. 0.95 cosine on all-MiniLM-L6-v2 is near-paraphrase,
  not merely same-topic. "How do I request leave?" and "How do I cancel leave?"
  sit far below it.
* Namespacing on everything that changes the answer — model, prompt, top_k and
  the document filter. A cached answer from a different corpus scope or a
  different model is not a hit, however similar the question.
* A TTL, so an edited corpus stops being answered from memory.

Only clean answers are stored. A blocked, errored or abstained response is not
a cheaper version of a good one, and caching it would pin a failure in place
for the rest of its TTL.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from dataclasses import dataclass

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

    def as_dict(self) -> dict:
        return {
            "status": "hit",
            "similarity": self.similarity,
            "age_seconds": self.age_seconds,
            "matched_question": self.question,
            "tokens_avoided": self.tokens_avoided,
            "usd_avoided": self.usd_avoided,
            "cost_basis": self.cost_basis,
        }


def namespace_for(
    model: str,
    prompt_fingerprint: str,
    top_k: int,
    document_ids: list[str] | None,
) -> str:
    """Everything that changes the answer for a given question.

    Document ids are sorted so the same filter expressed in a different order
    is the same namespace, and hashed rather than concatenated so the key stays
    a fixed length however many documents were selected.
    """
    scope = "|".join(sorted(document_ids or [])) or "all"
    material = f"{model}|{prompt_fingerprint}|{top_k}|{scope}"
    return hashlib.sha256(material.encode()).hexdigest()[:32]


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _pack(vector: list[float]) -> bytes:
    import numpy as np

    return np.asarray(vector, dtype="float32").tobytes()


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


class SemanticCache:
    """Cosine-similarity answer cache.

    ``embed`` is injected rather than imported so tests do not load a
    sentence-transformer, and so the cache never becomes the thing that decides
    which embedding model the application uses.
    """

    def __init__(
        self,
        store: CacheStore,
        embed,
        threshold: float = 0.95,
        ttl_seconds: float = 3600.0,
        max_entries: int = 200,
    ):
        self.store = store
        self.embed = embed
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries

    async def lookup(self, namespace: str, question: str) -> CacheHit | None:
        import numpy as np

        query_vector = _normalize(await self._embed(question))
        candidates = await self.store.vectors(namespace)
        if not candidates:
            await self.store.incr({MISSES: 1})
            return None

        current = now()
        fresh = [
            (entry_id, vector, created)
            for entry_id, vector, created in candidates
            if self.ttl_seconds <= 0 or current - created <= self.ttl_seconds
        ]
        if not fresh:
            await self.store.incr({MISSES: 1})
            return None

        matrix = np.frombuffer(b"".join(v for _, v, _ in fresh), dtype="float32")
        matrix = matrix.reshape(len(fresh), -1)
        query = np.asarray(query_vector, dtype="float32")
        if matrix.shape[1] != query.shape[0]:
            # The embedding model changed under a populated cache. Every stored
            # vector is meaningless now, so treat the whole namespace as absent
            # rather than comparing across dimensions.
            logger.warning(
                "semantic cache dimension mismatch, ignoring entries",
                stored=int(matrix.shape[1]),
                current=int(query.shape[0]),
            )
            await self.store.incr({MISSES: 1})
            return None

        # Both sides are unit vectors, so the dot product is the cosine.
        similarities = matrix @ query
        best = int(similarities.argmax())
        best_similarity = float(similarities[best])
        if best_similarity < self.threshold:
            await self.store.incr({MISSES: 1})
            return None

        entry_id, _, created = fresh[best]
        payload = await self.store.payload(namespace, entry_id)
        if payload is None:
            # Vector present, answer gone: a trimmed or partially-written entry.
            await self.store.incr({MISSES: 1})
            return None

        usd = payload.get("usd_avoided")
        tokens = int(payload.get("tokens_avoided", 0) or 0)
        counters = {HITS: 1, TOKENS_AVOIDED: tokens}
        if usd is not None:
            counters[USD_AVOIDED] = float(usd)
            counters[PRICED_HITS] = 1
        await self.store.incr(counters)

        return CacheHit(
            answer=payload.get("answer", ""),
            sources=payload.get("sources", []),
            similarity=best_similarity,
            age_seconds=max(0.0, current - created),
            question=payload.get("question", ""),
            tokens_avoided=tokens,
            usd_avoided=usd,
            cost_basis=payload.get("cost_basis", "unknown"),
        )

    async def remember(
        self,
        namespace: str,
        question: str,
        answer: str,
        sources: list[dict],
        tokens: int,
        usd: float | None,
        cost_basis: str,
    ) -> None:
        """Record an answer so a later paraphrase can reuse it.

        ``tokens`` and ``usd`` are what this generation actually cost; they are
        what a future hit will report as avoided. Storing them per entry rather
        than assuming a flat rate keeps the saving honest when the model or its
        pricing changes mid-cache.
        """
        if not answer.strip():
            return
        vector = _normalize(await self._embed(question))
        await self.store.add(
            namespace,
            StoredEntry(
                entry_id=uuid.uuid4().hex,
                vector=_pack(vector),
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
        )

    async def summary(self) -> dict:
        counters = await self.store.counters()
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
        return await self.store.clear()

    async def _embed(self, text: str) -> list[float]:
        result = self.embed(text)
        if hasattr(result, "__await__"):
            result = await result
        return list(result)
