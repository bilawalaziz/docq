import pytest
from httpx import ASGITransport, AsyncClient

from app.api import query as query_api
from app.main import create_app
from app.services.cache.semantic import SemanticCache
from app.services.cache.store import MemoryCacheStore

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    transport = ASGITransport(app=create_app())
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
def cache(monkeypatch):
    instance = SemanticCache(
        store=MemoryCacheStore(),
        embed=lambda text: [1.0, 0.0, 0.0],
        threshold=0.95,
    )
    monkeypatch.setattr(query_api, "get_semantic_cache", lambda: instance)
    return instance


@pytest.fixture
def no_cache(monkeypatch):
    monkeypatch.setattr(query_api, "get_semantic_cache", lambda: None)


class TestSummary:
    async def test_reports_disabled_when_switched_off(self, client, no_cache):
        response = await client.get("/query/cache")

        assert response.status_code == 200
        assert response.json()["enabled"] is False

    async def test_hit_rate_is_null_before_any_lookup(self, client, cache):
        response = await client.get("/query/cache")

        body = response.json()
        assert body["enabled"] is True
        # Not 0.0: no lookups have happened, so there is no rate yet.
        assert body["hit_rate"] is None

    async def test_reports_the_saving_after_a_hit(self, client, cache):
        await cache.remember("ns", "q", "answer", [], 1200, 0.0034, "priced")
        await cache.lookup("ns", "q")

        body = (await client.get("/query/cache")).json()

        assert body["hits"] == 1
        assert body["tokens_avoided"] == 1200
        assert body["usd_avoided"] == pytest.approx(0.0034)
        assert body["priced_hits"] == 1

    async def test_separates_unpriced_hits(self, client, cache):
        await cache.remember("ns", "q", "answer", [], 800, None, "local")
        await cache.lookup("ns", "q")

        body = (await client.get("/query/cache")).json()

        assert body["tokens_avoided"] == 800
        assert body["usd_avoided"] == 0.0
        assert body["unpriced_hits"] == 1


class TestClear:
    async def test_removes_entries(self, client, cache):
        await cache.remember("ns", "q", "answer", [], 10, None, "local")

        body = (await client.delete("/query/cache")).json()

        assert body["removed"] == 1
        assert await cache.lookup("ns", "q") is None

    async def test_keeps_the_counters(self, client, cache):
        # So the hit rate stays comparable across a corpus reload.
        await cache.remember("ns", "q", "answer", [], 10, None, "local")
        await cache.lookup("ns", "q")

        await client.delete("/query/cache")

        assert (await client.get("/query/cache")).json()["hits"] == 1

    async def test_is_harmless_when_switched_off(self, client, no_cache):
        response = await client.delete("/query/cache")

        assert response.status_code == 200
        assert response.json() == {"enabled": False, "removed": 0}


class TestInvalidateOne:
    async def test_removes_the_named_entry(self, client, cache):
        await cache.remember("ns", "q", "answer", [], 10, None, "local")
        entry_id = (await cache.lookup("ns", "q")).entry_id

        response = await client.delete(f"/query/cache/{entry_id}")

        assert response.json() == {"enabled": True, "removed": True}
        assert await cache.lookup("ns", "q") is None

    async def test_an_unknown_id_is_404(self, client, cache):
        response = await client.delete("/query/cache/nope")

        assert response.status_code == 404

    async def test_an_unreachable_cache_is_503(self, client, cache):
        async def down(entry_id):
            raise ConnectionError("valkey down")

        cache.store.invalidate = down

        response = await client.delete("/query/cache/x")

        assert response.status_code == 503


class TestQueryFailure:
    async def test_an_unavailable_model_is_503_not_an_answer(self, client, monkeypatch):
        from app.dependencies import get_qa_service
        from app.services.llm.base import LLMUnavailable

        class Service:
            async def answer_question(self, **kwargs):
                raise LLMUnavailable("llama3.2:1b")

        app = client._transport.app
        app.dependency_overrides[get_qa_service] = lambda: Service()

        response = await client.post("/query", json={"question": "when is rent due"})

        assert response.status_code == 503
        assert "llama3.2:1b" in response.json()["detail"]
        assert "sources" not in response.json()


class TestMetrics:
    async def test_cache_metrics_are_exposed(self, client, cache):
        await cache.remember("ns", "q", "answer", [], 10, None, "local")
        await cache.lookup("ns", "q")

        body = (await client.get("/metrics/")).text

        for name in (
            "semantic_cache_hits_total",
            "semantic_cache_misses_total",
            "semantic_cache_errors_total",
            "semantic_cache_lookup_duration_seconds",
            "semantic_cache_embedding_duration_seconds",
            "semantic_cache_write_duration_seconds",
            "semantic_cache_hit_ratio",
        ):
            assert name in body
