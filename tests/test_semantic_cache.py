import math

import pytest

from app.services.cache.semantic import SemanticCache, fingerprint, namespace_for
from app.services.cache.store import MemoryCacheStore

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def unit(*values) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values] if norm else list(values)


class Embedder:
    """Maps whole questions to fixed vectors, so similarity is set by the test
    rather than by a model's opinion of two strings."""

    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = vectors
        self.calls = 0

    def __call__(self, text: str) -> list[float]:
        self.calls += 1
        return self.vectors.get(text, [1.0, 0.0, 0.0])


def build(vectors, **kwargs):
    store = MemoryCacheStore()
    cache = SemanticCache(store=store, embed=Embedder(vectors), **kwargs)
    return cache, store


async def remember(cache, question, answer="cached answer", tokens=100, usd=0.002):
    await cache.remember(
        namespace="ns",
        question=question,
        answer=answer,
        sources=[{"chunk_id": "c1"}],
        tokens=tokens,
        usd=usd,
        cost_basis="priced",
    )


class TestMatching:
    async def test_a_paraphrase_hits(self):
        vectors = {
            "how much parental leave do I get": unit(1.0, 0.05, 0.0),
            "what is the parental leave policy": unit(1.0, 0.0, 0.0),
        }
        cache, _ = build(vectors, threshold=0.95)
        await remember(cache, "what is the parental leave policy")

        hit = await cache.lookup("ns", "how much parental leave do I get")

        assert hit is not None
        assert hit.answer == "cached answer"
        assert hit.similarity > 0.95

    async def test_a_different_question_misses(self):
        vectors = {
            "how do I cancel leave": unit(0.0, 1.0, 0.0),
            "what is the parental leave policy": unit(1.0, 0.0, 0.0),
        }
        cache, _ = build(vectors, threshold=0.95)
        await remember(cache, "what is the parental leave policy")

        assert await cache.lookup("ns", "how do I cancel leave") is None

    async def test_a_near_miss_below_the_threshold_is_a_miss(self):
        vectors = {
            "a": unit(1.0, 0.0, 0.0),
            "b": unit(1.0, 0.5, 0.0),  # cosine ~0.894
        }
        cache, _ = build(vectors, threshold=0.95)
        await remember(cache, "a")

        assert await cache.lookup("ns", "b") is None

    async def test_picks_the_closest_of_several_entries(self):
        vectors = {
            "query": unit(1.0, 0.1, 0.0),
            "far": unit(1.0, 0.6, 0.0),
            "near": unit(1.0, 0.12, 0.0),
        }
        cache, _ = build(vectors, threshold=0.9)
        await remember(cache, "far", answer="wrong")
        await remember(cache, "near", answer="right")

        hit = await cache.lookup("ns", "query")

        assert hit.answer == "right"

    async def test_an_empty_namespace_misses(self):
        cache, _ = build({})

        assert await cache.lookup("ns", "anything") is None


class TestIsolation:
    async def test_another_namespace_does_not_see_the_entry(self):
        cache, _ = build({"q": unit(1.0, 0.0, 0.0)})
        await remember(cache, "q")

        assert await cache.lookup("other-ns", "q") is None

    def test_the_document_filter_changes_the_namespace(self):
        # A cached answer computed over one document set is simply a different
        # answer, however identical the question.
        a = namespace_for("m", "p", 5, ["doc-a"])
        b = namespace_for("m", "p", 5, ["doc-b"])

        assert a != b

    def test_document_order_does_not_change_the_namespace(self):
        a = namespace_for("m", "p", 5, ["doc-a", "doc-b"])
        b = namespace_for("m", "p", 5, ["doc-b", "doc-a"])

        assert a == b

    def test_no_filter_differs_from_a_filter(self):
        assert namespace_for("m", "p", 5, None) != namespace_for("m", "p", 5, ["doc-a"])

    def test_the_model_changes_the_namespace(self):
        assert namespace_for("llama3.2:1b", "p", 5, None) != namespace_for(
            "gpt-4o-mini", "p", 5, None
        )

    def test_editing_the_prompt_changes_the_namespace(self):
        # Otherwise a prompt change is invisible until every entry expires.
        assert namespace_for("m", fingerprint("v1"), 5, None) != namespace_for(
            "m", fingerprint("v2"), 5, None
        )

    def test_top_k_changes_the_namespace(self):
        assert namespace_for("m", "p", 5, None) != namespace_for("m", "p", 10, None)


class TestExpiry:
    async def test_an_expired_entry_is_not_returned(self, monkeypatch):
        cache, store = build({"q": unit(1.0, 0.0, 0.0)}, ttl_seconds=60)
        await remember(cache, "q")
        for entry in store._entries["ns"].values():
            entry.created_at -= 120

        assert await cache.lookup("ns", "q") is None

    async def test_a_zero_ttl_means_no_expiry(self):
        cache, store = build({"q": unit(1.0, 0.0, 0.0)}, ttl_seconds=0)
        await remember(cache, "q")
        for entry in store._entries["ns"].values():
            entry.created_at -= 10_000

        assert await cache.lookup("ns", "q") is not None

    async def test_the_oldest_entry_is_evicted_at_capacity(self):
        cache, store = build(
            {
                "a": unit(1.0, 0.0, 0.0),
                "b": unit(0.0, 1.0, 0.0),
                "c": unit(0.0, 0.0, 1.0),
            },
            max_entries=2,
        )
        await remember(cache, "a")
        await remember(cache, "b")
        await remember(cache, "c")

        assert len(store._entries["ns"]) == 2
        assert await cache.lookup("ns", "a") is None


class TestWhatIsStored:
    async def test_an_empty_answer_is_not_stored(self):
        cache, store = build({"q": unit(1.0, 0.0, 0.0)})
        await cache.remember("ns", "q", "   ", [], 0, None, "unknown")

        assert store._entries == {}

    async def test_a_hit_returns_the_original_sources(self):
        cache, _ = build({"q": unit(1.0, 0.0, 0.0)})
        await remember(cache, "q")

        hit = await cache.lookup("ns", "q")

        assert hit.sources == [{"chunk_id": "c1"}]

    async def test_a_hit_reports_the_question_it_matched(self):
        # Shown to the user so a wrong match is visible rather than silent.
        cache, _ = build({"q": unit(1.0, 0.0, 0.0)})
        await remember(cache, "q")

        hit = await cache.lookup("ns", "q")

        assert hit.question == "q"


class TestSavings:
    async def test_a_hit_reports_what_it_avoided(self):
        cache, _ = build({"q": unit(1.0, 0.0, 0.0)})
        await remember(cache, "q", tokens=1500, usd=0.0031)

        hit = await cache.lookup("ns", "q")

        assert hit.tokens_avoided == 1500
        assert hit.usd_avoided == pytest.approx(0.0031)

    async def test_savings_accumulate_across_hits(self):
        cache, _ = build({"q": unit(1.0, 0.0, 0.0)})
        await remember(cache, "q", tokens=100, usd=0.002)
        await cache.lookup("ns", "q")
        await cache.lookup("ns", "q")

        summary = await cache.summary()

        assert summary["hits"] == 2
        assert summary["tokens_avoided"] == 200
        assert summary["usd_avoided"] == pytest.approx(0.004)

    async def test_an_unpriced_hit_saves_tokens_but_no_money(self):
        # A self-hosted model. Counting it as a $0 saving would understate the
        # cache as badly as inventing a price would overstate it.
        cache, _ = build({"q": unit(1.0, 0.0, 0.0)})
        await cache.remember("ns", "q", "answer", [], 900, None, "local")
        await cache.lookup("ns", "q")

        summary = await cache.summary()

        assert summary["tokens_avoided"] == 900
        assert summary["usd_avoided"] == 0.0
        assert summary["unpriced_hits"] == 1
        assert summary["priced_hits"] == 0

    async def test_hit_rate_is_none_before_any_lookup(self):
        cache, _ = build({})

        assert (await cache.summary())["hit_rate"] is None

    async def test_hit_rate_counts_misses(self):
        cache, _ = build({"q": unit(1.0, 0.0, 0.0), "z": unit(0.0, 1.0, 0.0)})
        await remember(cache, "q")
        await cache.lookup("ns", "q")
        await cache.lookup("ns", "z")

        assert (await cache.summary())["hit_rate"] == pytest.approx(0.5)


class TestRobustness:
    async def test_a_changed_embedding_dimension_does_not_crash(self):
        # Swapping the embedding model invalidates every stored vector. The
        # cache must report a miss, not raise on a shape mismatch.
        cache, _ = build({"q": [1.0, 0.0, 0.0]})
        await remember(cache, "q")
        cache.embed = lambda text: [1.0, 0.0, 0.0, 0.0]

        assert await cache.lookup("ns", "q") is None

    async def test_an_entry_without_its_payload_is_a_miss(self):
        cache, store = build({"q": unit(1.0, 0.0, 0.0)})
        await remember(cache, "q")
        for entry in store._entries["ns"].values():
            entry.payload = None

        assert await cache.lookup("ns", "q") is None

    async def test_a_store_that_cannot_search_is_a_bypass_not_an_error(self):
        cache, store = build({"q": unit(1.0, 0.0, 0.0)})

        async def down(*args):
            raise ConnectionError("valkey down")

        store.nearest = down

        result = await cache.search("ns", "q")

        assert result.status == "bypass"
        assert result.hit is None

    async def test_unreachable_counters_report_zero_rather_than_raise(self):
        cache, store = build({})

        async def down():
            raise ConnectionError("valkey down")

        store.counters = down

        assert (await cache.summary())["hits"] == 0

    async def test_health_check_reports_an_unreachable_store(self):
        cache, store = build({})

        async def down():
            raise ConnectionError("valkey down")

        store.ping = down

        assert await cache.health_check() is False

    async def test_clear_removes_entries_but_keeps_counters(self):
        cache, _ = build({"q": unit(1.0, 0.0, 0.0)})
        await remember(cache, "q")
        await cache.lookup("ns", "q")

        removed = await cache.clear()

        assert removed == 1
        assert await cache.lookup("ns", "q") is None
        assert (await cache.summary())["hits"] == 1


class TestInvalidation:
    async def test_one_entry_can_be_removed(self):
        cache, _ = build({"q": unit(1.0, 0.0, 0.0)})
        await remember(cache, "q")
        hit = await cache.lookup("ns", "q")

        assert await cache.invalidate(hit.entry_id) is True
        assert await cache.lookup("ns", "q") is None
        assert await cache.invalidate(hit.entry_id) is False

    async def test_a_namespace_can_be_cleared_alone(self):
        cache, _ = build({"q": unit(1.0, 0.0, 0.0)})
        await remember(cache, "q")
        await cache.remember("other", "q", "kept", [], 0, None, "local")

        assert await cache.clear_namespace("ns") == 1
        assert await cache.lookup("ns", "q") is None
        assert (await cache.lookup("other", "q")).answer == "kept"


class TestNamespaceScope:
    def test_the_library_version_changes_an_unfiltered_namespace(self):
        assert namespace_for("m", "p", 5, None, corpus_version=1) != namespace_for(
            "m", "p", 5, None, corpus_version=2
        )

    def test_the_library_version_does_not_change_a_filtered_namespace(self):
        # Uploaded documents never change, so a filtered answer stays valid.
        assert namespace_for("m", "p", 5, ["d"], corpus_version=1) == namespace_for(
            "m", "p", 5, ["d"], corpus_version=2
        )

    def test_the_embedding_model_changes_the_namespace(self):
        assert namespace_for("m", "p", 5, None, embedding_model="a") != namespace_for(
            "m", "p", 5, None, embedding_model="b"
        )

    def test_a_scope_keeps_tenants_apart(self):
        assert namespace_for("m", "p", 5, None, scope="tenant-a") != namespace_for(
            "m", "p", 5, None, scope="tenant-b"
        )
