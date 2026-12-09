import asyncio
import math
import os
import uuid

import pytest

from app.services.cache.semantic import SemanticCache, namespace_for
from app.services.cache.store import ValkeySearchCacheStore

URL = os.environ.get("VALKEY_TEST_URL")

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(not URL, reason="VALKEY_TEST_URL not set (needs valkey-bundle)"),
]

DIM = 384


@pytest.fixture
def anyio_backend():
    return "asyncio"


def basis(i: int, j: int | None = None, mix: float = 0.0) -> list[float]:
    v = [0.0] * DIM
    v[i] = 1.0
    if j is not None:
        v[j] = mix
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


@pytest.fixture
async def store():
    # A fresh index and key prefix per test; only those are removed afterwards.
    name = f"test_idx_{uuid.uuid4().hex[:8]}"
    s = ValkeySearchCacheStore(url=URL, index_name=name, dim=DIM)
    yield s
    client = s._connect()
    async for key in client.scan_iter(match=f"docq:sc:{name}:*"):
        await client.delete(key)
    await client.execute_command("FT.DROPINDEX", name)
    await client.aclose()


def cache_on(store, vectors, **kwargs):
    return SemanticCache(
        store=store, embed=lambda text: vectors[text], **kwargs
    )


async def remember(cache, namespace, question, answer="cached"):
    await cache.remember(namespace, question, answer, [{"chunk_id": "c1"}], 10, None, "local")


class TestIndex:
    async def test_the_index_is_created_once_even_when_raced(self, store):
        twin = ValkeySearchCacheStore(url=URL, index_name=store.index_name, dim=DIM)
        await asyncio.gather(store.ensure_index(), twin.ensure_index())

        names = await store._connect().execute_command("FT._LIST")

        assert store.index_name.encode() in names
        await twin._connect().aclose()

    async def test_a_recreated_index_finds_entries_written_before_it(self, store):
        # What a restart without a snapshot of the index would look like.
        cache = cache_on(store, {"q": basis(0)})
        await remember(cache, "ns", "q")
        await store._connect().execute_command("FT.DROPINDEX", store.index_name)

        fresh = ValkeySearchCacheStore(url=URL, index_name=store.index_name, dim=DIM)
        await fresh.ensure_index()
        # Existing keys are backfilled in the background.
        for _ in range(50):
            info = await fresh._connect().ft(store.index_name).info()
            if info.get("state") == "ready":
                break
            await asyncio.sleep(0.1)
        hit = await cache_on(fresh, {"q": basis(0)}).lookup("ns", "q")

        assert hit is not None and hit.answer == "cached"
        await fresh._connect().aclose()


class TestSearch:
    async def test_distance_is_converted_to_similarity(self, store):
        near = basis(0, 1, 0.3)  # cosine with basis(0) = 1/sqrt(1.09)
        cache = cache_on(store, {"a": basis(0), "b": near}, threshold=0.0)
        await remember(cache, "ns", "a")

        identical = await cache.lookup("ns", "a")
        close = await cache.lookup("ns", "b")

        assert identical.similarity == pytest.approx(1.0, abs=1e-5)
        assert close.similarity == pytest.approx(1 / math.sqrt(1.09), abs=1e-5)

    async def test_the_threshold_decides(self, store):
        cache = cache_on(
            store, {"a": basis(0), "b": basis(0, 1, 0.5)}, threshold=0.95
        )  # cosine ~0.894
        await remember(cache, "ns", "a")

        assert (await cache.search("ns", "b")).status == "miss"

    async def test_the_closest_entry_wins(self, store):
        cache = cache_on(
            store,
            {"q": basis(0, 1, 0.1), "far": basis(0, 1, 0.6), "near": basis(0, 1, 0.12)},
            threshold=0.9,
        )
        await remember(cache, "ns", "far", "wrong")
        await remember(cache, "ns", "near", "right")

        assert (await cache.lookup("ns", "q")).answer == "right"

    async def test_namespaces_do_not_see_each_other(self, store):
        cache = cache_on(store, {"q": basis(0)})
        await remember(cache, "tenant-a", "q")

        assert await cache.lookup("tenant-b", "q") is None
        assert await cache.lookup("tenant-a", "q") is not None


class TestLifetime:
    async def test_an_expired_entry_is_gone(self, store):
        cache = cache_on(store, {"q": basis(0)}, ttl_seconds=1)
        await remember(cache, "ns", "q")
        assert await cache.lookup("ns", "q") is not None

        await asyncio.sleep(2.2)

        assert await cache.lookup("ns", "q") is None

    async def test_entries_carry_a_ttl(self, store):
        cache = cache_on(store, {"q": basis(0)}, ttl_seconds=600)
        await remember(cache, "ns", "q")
        hit = await cache.lookup("ns", "q")

        ttl = await store._connect().ttl(store._entry_prefix + hit.entry_id)

        assert 0 < ttl <= 600

    async def test_the_oldest_entry_goes_at_the_cap(self, store):
        cache = cache_on(
            store, {"a": basis(0), "b": basis(1), "c": basis(2)}, max_entries=2
        )
        for q in ("a", "b", "c"):
            await remember(cache, "ns", q)
            await asyncio.sleep(0.01)

        assert await cache.lookup("ns", "a") is None
        assert await cache.lookup("ns", "c") is not None

    async def test_invalidate_one_entry(self, store):
        cache = cache_on(store, {"q": basis(0)})
        await remember(cache, "ns", "q")
        hit = await cache.lookup("ns", "q")

        assert await cache.invalidate(hit.entry_id) is True
        assert await cache.lookup("ns", "q") is None

    async def test_clear_one_namespace(self, store):
        cache = cache_on(store, {"q": basis(0)})
        await remember(cache, "ns", "q")
        await remember(cache, "other", "q", "kept")

        assert await cache.clear_namespace("ns") == 1
        assert (await cache.lookup("other", "q")).answer == "kept"


class TestRealEmbeddings:
    async def test_dimension_and_a_paraphrase_against_an_unrelated_question(self, store):
        from app.services.embeddings import embed_texts, embedding_dimension

        assert embedding_dimension() == DIM
        cache = SemanticCache(
            store=store, embed=lambda t: embed_texts([t])[0], threshold=0.0
        )
        await remember(cache, "ns", "What is the parental leave policy?")

        paraphrase = await cache.lookup("ns", "What's the policy on parental leave?")
        unrelated = await cache.lookup("ns", "How do I reset my VPN password?")

        assert paraphrase.similarity > 0.9
        assert unrelated.similarity < 0.3


class TestNeighbours:
    async def test_corpus_version_reads_and_bumps(self):
        import redis
        from redis import asyncio as aioredis

        from app.services.corpus import VERSION_KEY, bump_version, current_version

        sync = redis.Redis.from_url(URL + "/14")
        aclient = aioredis.from_url(URL + "/14")
        try:
            sync.delete(VERSION_KEY)
            assert await current_version(aclient) == 0
            bump_version(sync)
            bump_version(sync)
            assert await current_version(aclient) == 2
        finally:
            sync.delete(VERSION_KEY)
            await aclient.aclose()

    def test_celery_messages_round_trip(self):
        # Celery's broker transport is kombu's redis transport.
        from kombu import Connection

        queue_name = f"docq-test-{uuid.uuid4().hex[:8]}"
        with Connection(URL + "/14") as conn:
            queue = conn.SimpleQueue(queue_name)
            queue.put({"task": "ping"})
            message = queue.get(timeout=5)
            assert message.payload == {"task": "ping"}
            message.ack()
            queue.clear()
            queue.close()

    def test_namespace_is_tag_safe(self):
        assert all(c in "0123456789abcdef" for c in namespace_for("m", "p", 5, None))
