"""Retriever decorators used to compose evaluation configurations.

Reranking normally happens *inside* each retriever, driven by a process-global
singleton. That makes it impossible to compare rerankers in one process, so the
harness switches the built-in off and applies rerankers explicitly instead.
"""

import asyncio

from app.core.logging import get_logger
from app.services.retrieval.base import ChunkResult

logger = get_logger(__name__)


def disable_builtin_reranker() -> None:
    """Stop retrievers reranking on their own.

    Without this, a RERANKER_MODEL in the environment makes every configuration
    rerank twice and the "no reranker" baseline is not actually one.
    """
    from app.config import settings
    from app.services.retrieval import base, vector

    previous = settings.reranker_model
    settings.reranker_model = None
    # Both modules keep their own singleton; clearing only one leaves the other
    # reranking silently.
    base._reranker = None
    vector._reranker = None

    if previous:
        logger.info("disabled built-in reranker for evaluation", was=previous)


class NoopReranker:
    """Control condition: same candidate pool, no reordering."""

    name = "noop"

    def rerank(self, query: str, chunks: list[ChunkResult]) -> list[ChunkResult]:
        return chunks


class CachedRetriever:
    """Serves identical queries from a shared cache.

    Two reasons this is required rather than an optimisation: HybridRetriever
    rebuilds a BM25 index over the whole corpus on every call, and every
    reranker in a comparison must see the *same* candidate pool for the
    comparison to isolate reranking.
    """

    def __init__(self, inner, cache: dict, key: str = ""):
        self.inner = inner
        self.cache = cache
        self.key = key or type(inner).__name__

    async def retrieve(
        self, query: str, top_k: int = 5, filter_doc_ids: list[str] | None = None
    ) -> list[ChunkResult]:
        cache_key = (self.key, query, top_k, tuple(filter_doc_ids or ()))
        if cache_key not in self.cache:
            self.cache[cache_key] = await self.inner.retrieve(
                query, top_k=top_k, filter_doc_ids=filter_doc_ids
            )
        # Copies, because rerankers mutate scores and sort in place; handing out
        # the cached objects would let the first reranker corrupt the pool.
        return [chunk.model_copy() for chunk in self.cache[cache_key]]


class RerankingRetriever:
    """Fetches a wider candidate pool, reranks it, then truncates to top_k."""

    def __init__(self, inner, reranker, candidate_multiplier: int = 4):
        self.inner = inner
        self.reranker = reranker
        self.candidate_multiplier = candidate_multiplier

    async def retrieve(
        self, query: str, top_k: int = 5, filter_doc_ids: list[str] | None = None
    ) -> list[ChunkResult]:
        fetch_k = max(top_k * self.candidate_multiplier, top_k)
        candidates = await self.inner.retrieve(
            query, top_k=fetch_k, filter_doc_ids=filter_doc_ids
        )
        if not candidates:
            return []
        reranked = await asyncio.to_thread(self.reranker.rerank, query, candidates)
        return reranked[:top_k]
