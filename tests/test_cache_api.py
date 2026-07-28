"""The cache reporting endpoints.

These exist so the saving is checkable rather than asserted. The cases worth
pinning are the ones where the honest answer is "nothing to report": a cache
that is switched off, and one that has never been asked anything.
"""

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
