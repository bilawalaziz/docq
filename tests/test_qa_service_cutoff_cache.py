import math

import pytest
from langchain_core.prompts import PromptTemplate

from app.services.cache.semantic import SemanticCache
from app.services.cache.store import MemoryCacheStore
from app.services.guardrails import build_input_guard, build_output_guard
from app.services.llm.base import LLMUnavailable
from app.services.qa.confidence import ConfidenceFilter
from app.services.qa.qa_service import ABSTAIN_MESSAGE, QAService

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeChunk:
    def __init__(self, text="Rent is due monthly.", relevance=0.8, chunk_id="c1"):
        self.text = text
        self.score = 0.9
        self.relevance = relevance
        self.chunk_id = chunk_id
        self.document_id = "d1"
        self.document_name = "contract.pdf"


class CountingRetriever:
    def __init__(self, chunks):
        self._chunks = chunks
        self.calls = 0

    async def retrieve(self, query, top_k=5, filter_doc_ids=None):
        self.calls += 1
        return self._chunks


class FakePromptManager:
    def __init__(self, text="{context}\n\nQ: {query}"):
        self.text = text

    def get_prompt(self, name):
        template = PromptTemplate.from_template(self.text)
        template.metadata = {}
        return template


class CountingLLM:
    def __init__(self, answer="An answer."):
        self.answer = answer
        self.calls = 0

    async def generate(self, prompt, **kwargs):
        self.calls += 1
        return self.answer, {"input": 120, "output": 30, "total": 150}, {}

    @property
    def model_name(self):
        return "llama3.2:1b"


def unit(*values):
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def build_cache(vectors, **kwargs):
    return SemanticCache(
        store=MemoryCacheStore(),
        embed=lambda text: vectors.get(text, [1.0, 0.0, 0.0]),
        **kwargs,
    )


def build_service(
    chunks=None,
    llm=None,
    confidence_filter=None,
    cache=None,
    prompt_manager=None,
):
    return QAService(
        retriever=CountingRetriever(chunks if chunks is not None else [FakeChunk()]),
        prompt_manager=prompt_manager or FakePromptManager(),
        llm_provider=llm or CountingLLM(),
        input_guard=build_input_guard(),
        output_guard=build_output_guard(),
        provider_name="ollama",
        confidence_filter=confidence_filter,
        cache=cache,
    )


class TestCutoffInThePath:
    async def test_weak_chunks_never_reach_the_model(self):
        llm = CountingLLM()
        service = build_service(
            chunks=[
                FakeChunk("strong", relevance=0.9),
                FakeChunk("weak", relevance=0.1),
            ],
            llm=llm,
            confidence_filter=ConfidenceFilter(min_relevance=0.5),
        )

        result = await service.answer_question("q")

        assert result["stats"]["confidence"]["dropped"] == 1
        assert result["stats"]["confidence"]["kept"] == 1
        assert len(result["sources"]) == 1

    async def test_an_all_weak_result_set_skips_generation_entirely(self):
        # This is the saving. Nothing relevant was found, so nothing is billed.
        llm = CountingLLM()
        service = build_service(
            chunks=[FakeChunk(relevance=0.05), FakeChunk(relevance=0.02)],
            llm=llm,
            confidence_filter=ConfidenceFilter(min_relevance=0.5),
        )

        result = await service.answer_question("q")

        assert llm.calls == 0
        assert result["answer"] == ABSTAIN_MESSAGE
        assert result["stats"]["confidence"]["abstained"] is True
        assert result["stats"]["tokens"]["total"] == 0

    async def test_abstaining_returns_no_sources(self):
        # Citing passages the system just declared irrelevant would invite the
        # reader to treat them as an answer.
        service = build_service(
            chunks=[FakeChunk(relevance=0.05)],
            confidence_filter=ConfidenceFilter(min_relevance=0.5),
        )

        result = await service.answer_question("q")

        assert result["sources"] == []

    async def test_an_empty_retrieval_is_not_an_abstention(self):
        service = build_service(
            chunks=[], confidence_filter=ConfidenceFilter(min_relevance=0.5)
        )

        result = await service.answer_question("q")

        assert result["answer"] == "No relevant documents found."
        assert result["stats"]["confidence"] is None

    async def test_stats_report_the_cutoff_before_it_is_configured(self):
        service = build_service(chunks=[FakeChunk(relevance=0.4)])

        result = await service.answer_question("q")

        assert result["stats"]["confidence"]["enabled"] is False
        assert result["stats"]["confidence"]["considered"] == 1
        assert result["stats"]["confidence"]["top_relevance"] == 0.4

    async def test_the_cutoff_is_timed(self):
        service = build_service(confidence_filter=ConfidenceFilter(min_relevance=0.1))

        result = await service.answer_question("q")

        assert "confidence" in result["stats"]["timings_ms"]


class TestCacheInThePath:
    async def test_a_first_question_misses_and_is_stored(self):
        service = build_service(cache=build_cache({"q": unit(1.0, 0.0, 0.0)}))

        result = await service.answer_question("q")

        assert result["stats"]["cache"]["status"] == "miss"

    async def test_a_repeat_question_skips_retrieval_and_generation(self):
        llm = CountingLLM()
        service = build_service(llm=llm, cache=build_cache({"q": unit(1.0, 0.0, 0.0)}))
        await service.answer_question("q")

        result = await service.answer_question("q")

        assert llm.calls == 1
        assert service.retriever.calls == 1
        assert result["stats"]["cache"]["status"] == "hit"
        assert result["answer"] == "An answer."

    async def test_a_paraphrase_hits(self):
        vectors = {
            "when is rent due": unit(1.0, 0.0, 0.0),
            "what day do I pay rent": unit(1.0, 0.05, 0.0),
        }
        llm = CountingLLM()
        service = build_service(llm=llm, cache=build_cache(vectors, threshold=0.95))
        await service.answer_question("when is rent due")

        result = await service.answer_question("what day do I pay rent")

        assert llm.calls == 1
        assert result["stats"]["cache"]["status"] == "hit"

    async def test_a_hit_reports_what_it_avoided(self):
        service = build_service(cache=build_cache({"q": unit(1.0, 0.0, 0.0)}))
        await service.answer_question("q")

        result = await service.answer_question("q")

        assert result["stats"]["cache"]["tokens_avoided"] == 150

    async def test_a_hit_returns_the_original_sources(self):
        service = build_service(cache=build_cache({"q": unit(1.0, 0.0, 0.0)}))
        first = await service.answer_question("q")

        second = await service.answer_question("q")

        assert second["sources"] == first["sources"]

    async def test_a_different_document_filter_does_not_hit(self):
        llm = CountingLLM()
        service = build_service(llm=llm, cache=build_cache({"q": unit(1.0, 0.0, 0.0)}))
        await service.answer_question("q", document_ids=["doc-a"])

        result = await service.answer_question("q", document_ids=["doc-b"])

        assert llm.calls == 2
        assert result["stats"]["cache"]["status"] == "miss"

    async def test_editing_the_prompt_invalidates_the_cache(self):
        llm = CountingLLM()
        prompts = FakePromptManager()
        service = build_service(
            llm=llm,
            cache=build_cache({"q": unit(1.0, 0.0, 0.0)}),
            prompt_manager=prompts,
        )
        await service.answer_question("q")

        prompts.text = "Answer carefully.\n{context}\n\nQ: {query}"
        result = await service.answer_question("q")

        assert llm.calls == 2
        assert result["stats"]["cache"]["status"] == "miss"

    async def test_an_abstention_is_never_cached(self):
        # Caching a refusal would keep refusing for the rest of the TTL, even
        # after the missing document is uploaded.
        cache = build_cache({"q": unit(1.0, 0.0, 0.0)})
        llm = CountingLLM()
        service = build_service(
            chunks=[FakeChunk(relevance=0.01)],
            llm=llm,
            confidence_filter=ConfidenceFilter(min_relevance=0.5),
            cache=cache,
        )
        await service.answer_question("q")

        assert llm.calls == 0
        assert cache.store._entries == {}

    async def test_a_blocked_answer_is_never_cached(self):
        # A leaked system prompt is withheld, and storing the withheld response
        # would serve it back as though it were an answer.
        cache = build_cache({"q": unit(1.0, 0.0, 0.0)})
        service = build_service(
            llm=CountingLLM(
                answer="You are a helpful assistant answering from context."
            ),
            cache=cache,
        )

        result = await service.answer_question("q")

        assert result["blocked"] is True
        assert cache.store._entries == {}

    async def test_a_redacted_answer_is_cached_in_its_redacted_form(self):
        # PII is removed rather than blocked, so the answer is still usable —
        # but what gets stored must be the cleaned text, never the original.
        cache = build_cache({"q": unit(1.0, 0.0, 0.0)})
        service = build_service(
            llm=CountingLLM(answer="Contact me at test@example.com"),
            cache=cache,
        )
        await service.answer_question("q")

        namespace = next(iter(cache.store._entries))
        hit = await cache.lookup(namespace, "q")

        assert "test@example.com" not in hit.answer

    async def test_the_lookup_is_timed(self):
        service = build_service(cache=build_cache({"q": unit(1.0, 0.0, 0.0)}))

        result = await service.answer_question("q")

        assert "cache_lookup" in result["stats"]["timings_ms"]

    async def test_stats_say_disabled_when_there_is_no_cache(self):
        service = build_service()

        result = await service.answer_question("q")

        assert result["stats"]["cache"]["status"] == "disabled"

    async def test_a_failed_generation_raises_and_is_never_cached(self):
        cache = build_cache({"q": unit(1.0, 0.0, 0.0)})
        service = build_service(llm=FailingLLM(), cache=cache)

        with pytest.raises(LLMUnavailable):
            await service.answer_question("q")

        assert cache.store._entries == {}

    async def test_an_empty_generation_is_never_cached(self):
        cache = build_cache({"q": unit(1.0, 0.0, 0.0)})
        service = build_service(llm=CountingLLM(answer="   "), cache=cache)

        await service.answer_question("q")

        assert cache.store._entries == {}

    async def test_one_embedding_per_request(self):
        embedder = CountingEmbedder({"q": unit(1.0, 0.0, 0.0)})
        cache = SemanticCache(store=MemoryCacheStore(), embed=embedder)
        service = build_service(cache=cache)

        await service.answer_question("q")

        assert embedder.calls == 1

    async def test_a_hit_names_the_entry_so_it_can_be_invalidated(self):
        cache = build_cache({"q": unit(1.0, 0.0, 0.0)})
        llm = CountingLLM()
        service = build_service(llm=llm, cache=cache)
        await service.answer_question("q")
        entry_id = (await service.answer_question("q"))["stats"]["cache"]["entry_id"]

        assert await cache.invalidate(entry_id) is True
        result = await service.answer_question("q")

        assert result["stats"]["cache"]["status"] == "miss"
        assert llm.calls == 2


class TestLibraryVersion:
    async def test_a_new_upload_retires_answers_over_all_documents(self):
        version = Version()
        llm = CountingLLM()
        cache = build_cache({"q": unit(1.0, 0.0, 0.0)}, corpus_version=version)
        service = build_service(llm=llm, cache=cache)
        await service.answer_question("q")

        version.value += 1
        result = await service.answer_question("q")

        assert result["stats"]["cache"]["status"] == "miss"
        assert llm.calls == 2

    async def test_a_filtered_question_survives_an_upload(self):
        # The selected documents did not change, so neither did the answer.
        version = Version()
        llm = CountingLLM()
        cache = build_cache({"q": unit(1.0, 0.0, 0.0)}, corpus_version=version)
        service = build_service(llm=llm, cache=cache)
        await service.answer_question("q", document_ids=["doc-a"])

        version.value += 1
        result = await service.answer_question("q", document_ids=["doc-a"])

        assert result["stats"]["cache"]["status"] == "hit"

    async def test_an_unreadable_version_bypasses_the_cache(self):
        # A hit could predate the latest upload, so the cache is not trusted.
        cache = build_cache({"q": unit(1.0, 0.0, 0.0)}, corpus_version=broken_version)
        llm = CountingLLM()
        service = build_service(llm=llm, cache=cache)

        result = await service.answer_question("q")

        assert result["answer"] == "An answer."
        assert result["stats"]["cache"]["status"] == "bypass"
        assert cache.store._entries == {}


class TestFailOpen:
    async def test_a_cache_that_cannot_search_still_answers(self):
        cache = SemanticCache(store=BrokenStore(), embed=lambda t: unit(1.0, 0.0, 0.0))
        llm = CountingLLM()
        service = build_service(llm=llm, cache=cache)

        result = await service.answer_question("q")

        assert result["answer"] == "An answer."
        assert result["stats"]["cache"]["status"] == "bypass"
        assert llm.calls == 1

    async def test_a_failed_cache_write_still_returns_the_answer(self):
        store = MemoryCacheStore()

        async def refuse(*args, **kwargs):
            raise ConnectionError("valkey down")

        store.add = refuse
        cache = SemanticCache(store=store, embed=lambda t: unit(1.0, 0.0, 0.0))
        service = build_service(cache=cache)

        result = await service.answer_question("q")

        assert result["answer"] == "An answer."
        assert result["stats"]["cache"]["status"] == "miss"

    async def test_an_embedding_failure_bypasses_the_cache(self):
        def explode(text):
            raise RuntimeError("model not loaded")

        cache = SemanticCache(store=MemoryCacheStore(), embed=explode)
        service = build_service(cache=cache)

        result = await service.answer_question("q")

        assert result["answer"] == "An answer."
        assert result["stats"]["cache"]["status"] == "bypass"


class FailingLLM(CountingLLM):
    async def generate(self, prompt, **kwargs):
        raise ConnectionError("Failed to connect to Ollama.")


class CountingEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        return self.vectors.get(text, [1.0, 0.0, 0.0])


class Version:
    def __init__(self):
        self.value = 0

    async def __call__(self):
        return self.value


async def broken_version():
    raise ConnectionError("valkey down")


class BrokenStore(MemoryCacheStore):
    async def nearest(self, namespace, vector, k):
        raise ConnectionError("valkey down")
