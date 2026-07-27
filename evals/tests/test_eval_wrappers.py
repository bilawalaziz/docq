import pytest

from app.services.retrieval.base import ChunkResult
from evals.wrappers import CachedRetriever, NoopReranker, RerankingRetriever


def chunk(chunk_id, score):
    return ChunkResult(
        chunk_id=chunk_id, text=f"text {chunk_id}", score=score, document_id="d1"
    )


class FakeRetriever:
    def __init__(self, chunks=None):
        # `chunks or default` would treat an intentionally empty pool as absent.
        self.chunks = (
            [chunk("a", 0.9), chunk("b", 0.5), chunk("c", 0.1)]
            if chunks is None
            else chunks
        )
        self.calls = []

    async def retrieve(self, query, top_k=5, filter_doc_ids=None):
        self.calls.append({"query": query, "top_k": top_k, "filter": filter_doc_ids})
        return [c.model_copy() for c in self.chunks[:top_k]]


class ReverseReranker:
    """Mutates scores and sorts in place, like the real cross-encoder."""

    def rerank(self, query, chunks):
        for i, c in enumerate(chunks):
            c.score = float(i)
        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks


@pytest.mark.anyio
class TestCachedRetriever:
    async def test_repeats_are_served_from_cache(self):
        inner = FakeRetriever()
        cached = CachedRetriever(inner, {})

        await cached.retrieve("q", top_k=3)
        await cached.retrieve("q", top_k=3)

        assert len(inner.calls) == 1

    async def test_different_queries_are_cached_separately(self):
        inner = FakeRetriever()
        cached = CachedRetriever(inner, {})

        await cached.retrieve("one", top_k=3)
        await cached.retrieve("two", top_k=3)

        assert len(inner.calls) == 2

    async def test_top_k_is_part_of_the_key(self):
        inner = FakeRetriever()
        cached = CachedRetriever(inner, {})

        await cached.retrieve("q", top_k=3)
        await cached.retrieve("q", top_k=5)

        assert len(inner.calls) == 2

    async def test_callers_cannot_corrupt_the_cached_pool(self):
        # Rerankers mutate scores in place, so handing out the cached objects
        # would let the first configuration change what later ones see.
        inner = FakeRetriever()
        cache = {}
        cached = CachedRetriever(inner, cache)

        first = await cached.retrieve("q", top_k=3)
        first[0].score = 999.0
        second = await cached.retrieve("q", top_k=3)

        assert second[0].score == 0.9


@pytest.mark.anyio
class TestRerankingRetriever:
    async def test_fetches_a_wider_pool_then_truncates(self):
        inner = FakeRetriever()
        retriever = RerankingRetriever(inner, NoopReranker(), candidate_multiplier=4)

        results = await retriever.retrieve("q", top_k=2)

        assert inner.calls[0]["top_k"] == 8
        assert len(results) == 2

    async def test_applies_the_reranker_ordering(self):
        inner = FakeRetriever()
        retriever = RerankingRetriever(inner, ReverseReranker(), candidate_multiplier=1)

        results = await retriever.retrieve("q", top_k=3)

        assert [c.chunk_id for c in results] == ["c", "b", "a"]

    async def test_noop_reranker_preserves_order(self):
        inner = FakeRetriever()
        retriever = RerankingRetriever(inner, NoopReranker(), candidate_multiplier=1)

        results = await retriever.retrieve("q", top_k=3)

        assert [c.chunk_id for c in results] == ["a", "b", "c"]

    async def test_empty_pool_short_circuits(self):
        retriever = RerankingRetriever(FakeRetriever([]), ReverseReranker())

        assert await retriever.retrieve("q", top_k=3) == []

    async def test_filter_is_passed_through(self):
        inner = FakeRetriever()
        retriever = RerankingRetriever(inner, NoopReranker())

        await retriever.retrieve("q", top_k=2, filter_doc_ids=["d1"])

        assert inner.calls[0]["filter"] == ["d1"]

    async def test_rerankers_sharing_a_cache_see_the_same_pool(self):
        # The point of the cache: reranker comparisons must differ only in the
        # reranking, never in which candidates were available.
        inner = FakeRetriever()
        cache = {}
        a = RerankingRetriever(
            CachedRetriever(inner, cache), ReverseReranker(), candidate_multiplier=1
        )
        b = RerankingRetriever(
            CachedRetriever(inner, cache), NoopReranker(), candidate_multiplier=1
        )

        assert [c.chunk_id for c in await a.retrieve("q", top_k=3)] == ["c", "b", "a"]
        assert [c.chunk_id for c in await b.retrieve("q", top_k=3)] == ["a", "b", "c"]
        assert len(inner.calls) == 1


class TestDisableBuiltinReranker:
    def test_clears_setting_and_both_singletons(self, monkeypatch):
        # Two modules keep their own singleton; clearing one leaves the other
        # reranking, which silently double-reranks every configuration.
        from app.config import settings
        from app.services.retrieval import base, vector
        from evals.wrappers import disable_builtin_reranker

        monkeypatch.setattr(settings, "reranker_model", "some-model")
        monkeypatch.setattr(base, "_reranker", object())
        monkeypatch.setattr(vector, "_reranker", object())

        disable_builtin_reranker()

        assert settings.reranker_model is None
        assert base._reranker is None
        assert vector._reranker is None
        assert base.get_reranker() is None
