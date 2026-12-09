import uuid
from contextlib import contextmanager

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.prompts import PromptTemplate

from app.services.cache.semantic import SemanticCache
from app.services.cache.store import MemoryCacheStore
from app.services.guardrails import (
    build_context_guard,
    build_input_guard,
    build_output_guard,
)
from app.services.qa import qa_service as qa_module
from app.services.qa.confidence import ConfidenceFilter
from app.services.qa.estimate import (
    DEFAULT_OUTPUT_TOKENS,
    GenerationHistory,
    estimate_cost_range,
    estimate_generation,
)
from app.services.qa.qa_service import QAService

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Recorder:
    @contextmanager
    def start_as_current_observation(self, **kwargs):
        class Handle:
            trace_id = "c" * 32

            def update(self, **fields):
                pass

            def score_trace(self, **fields):
                pass

        yield Handle()

    def update_current_span(self, **kwargs):
        pass

    def flush(self):
        pass


@pytest.fixture(autouse=True)
def recorder(monkeypatch):
    monkeypatch.setattr(qa_module, "get_client", lambda: Recorder())


class FakeValkey:
    def __init__(self, fail=False):
        self.lists = {}
        self.fail = fail

    async def lpush(self, key, value):
        if self.fail:
            raise ConnectionError("down")
        self.lists.setdefault(key, []).insert(0, value)

    async def ltrim(self, key, start, end):
        self.lists[key] = self.lists[key][start : end + 1]

    async def lrange(self, key, start, end):
        if self.fail:
            raise ConnectionError("down")
        return self.lists.get(key, [])[start : end + 1]


class Chunk:
    text = "Employees get 16 weeks of paid parental leave."
    score = 0.9
    relevance = 0.8
    chunk_id = uuid.uuid4()
    document_id = uuid.uuid4()
    document_name = "handbook.pdf"


class Retriever:
    def __init__(self, relevance=0.8):
        self.relevance = relevance

    async def retrieve(self, query, top_k=5, filter_doc_ids=None):
        chunk = Chunk()
        chunk.relevance = self.relevance
        return [chunk]


class Prompts:
    def get_prompt(self, name):
        template = PromptTemplate.from_template("{context}\n\nQ: {query}")
        template.metadata = {}
        return template


class LLM:
    def __init__(self):
        self.calls = 0

    async def generate(self, prompt, **kwargs):
        self.calls += 1
        meta = {"time_to_first_token_ms": 1050.0, "load_duration_ms": 1000.0}
        return "Sixteen weeks.", {"input": 25, "output": 5, "total": 30}, meta

    @property
    def model_name(self):
        return "llama3.2:1b"


def sample(chars=400, inp=100, out=200, ttft=100.0, gen=2100.0):
    return {
        "prompt_chars": chars,
        "input_tokens": inp,
        "output_tokens": out,
        "ttft_ms": ttft,
        "generation_ms": gen,
    }


def service(llm=None, history=None, cache=None, retriever=None, confidence=None):
    return QAService(
        retriever=retriever or Retriever(),
        prompt_manager=Prompts(),
        llm_provider=llm or LLM(),
        input_guard=build_input_guard(),
        output_guard=build_output_guard(),
        context_guard=build_context_guard(),
        provider_name="ollama",
        confidence_filter=confidence,
        cache=cache,
        history=history,
    )


class TestEstimateGeneration:
    def test_without_history_uses_defaults_and_has_no_time(self):
        result = estimate_generation(4000, [])

        assert result["input_tokens"] == 1000
        assert result["output_tokens"] == DEFAULT_OUTPUT_TOKENS
        assert result["generation_ms"] is None
        assert result["samples"] == 0

    def test_rates_come_from_history(self):
        # 4 chars per token, 1 ms per prompt token, 10 ms per answer token.
        result = estimate_generation(800, [sample() for _ in range(5)])

        assert result["input_tokens"] == 200
        assert result["output_tokens"] == (200, 200, 200)
        assert result["generation_ms"] == pytest.approx((2200.0, 2200.0, 2200.0))

    def test_a_cold_model_load_does_not_skew_the_rate(self):
        samples = [sample() for _ in range(4)] + [sample(ttft=25_000.0, gen=27_000.0)]

        result = estimate_generation(400, samples)

        assert result["generation_ms"][1] == pytest.approx(2100.0)

    def test_answer_length_is_a_range(self):
        samples = [sample(out=o, gen=100 + 10 * o) for o in (100, 200, 300, 400, 500)]

        low, expected, high = estimate_generation(400, samples)["output_tokens"]

        assert low < expected < high

    def test_without_first_token_times_one_rate_covers_every_token(self):
        samples = [sample(ttft=None, inp=100, out=100, gen=2000.0)]

        result = estimate_generation(400, samples)

        assert result["generation_ms"][1] == pytest.approx(2000.0)


class TestCostRange:
    def test_local_model_is_zero_billed_with_a_cloud_twin(self):
        cost = estimate_cost_range(
            "ollama", "llama3.2:1b", 1_000_000, (0, 1_000_000, 2_000_000), 0, 0
        )

        assert cost["usd"] == (0.0, 0.0, 0.0)
        assert cost["cloud_equivalent_usd"] == pytest.approx((0.10, 0.20, 0.30))

    def test_hosted_model_uses_the_configured_rate(self):
        cost = estimate_cost_range(
            "openai", "gpt-4o-mini", 1_000_000, (0, 1_000_000, 0), 1.0, 2.0
        )

        assert cost["usd"] == pytest.approx((1.0, 3.0, 1.0))

    def test_hosted_model_without_a_rate_is_unknown(self):
        assert (
            estimate_cost_range("openai", "gpt-4o-mini", 10, (1, 2, 3), 0, 0)["usd"]
            is None
        )


class TestHistory:
    async def test_keeps_the_newest_samples(self):
        history = GenerationHistory(client=FakeValkey(), size=3)
        for out in range(5):
            await history.record("m", sample(out=out))

        assert [s["output_tokens"] for s in await history.samples("m")] == [4, 3, 2]

    async def test_an_unreachable_store_is_no_history_not_an_error(self):
        history = GenerationHistory(client=FakeValkey(fail=True))

        await history.record("m", sample())
        assert await history.samples("m") == []

    async def test_each_answer_is_recorded(self):
        history = GenerationHistory(client=FakeValkey())

        await service(history=history).answer_question("What is the leave policy?")

        [recorded] = await history.samples("llama3.2:1b")
        assert recorded["input_tokens"] == 25
        # The model's load time is left out of the rate.
        assert recorded["ttft_ms"] == 50.0
        assert recorded["generation_ms"] < 1000
        assert recorded["prompt_chars"] > 0


class TestServiceEstimate:
    async def test_estimates_without_calling_the_model(self):
        llm = LLM()
        history = GenerationHistory(client=FakeValkey())
        for _ in range(3):
            await history.record("llama3.2:1b", sample())

        result = await service(llm=llm, history=history).estimate(
            "What is the leave policy?"
        )

        assert llm.calls == 0
        assert result["path"] == "generate"
        assert result["history_samples"] == 3
        assert result["seconds"]["expected"] > 2.0
        assert result["tokens"]["output"]["expected"] == 200
        assert result["cost"]["basis"] == "local"
        assert result["cost"]["cloud_equivalent_usd"]["expected"] > 0

    async def test_no_history_still_gives_tokens_and_cost(self):
        result = await service(history=GenerationHistory(client=FakeValkey())).estimate(
            "leave?"
        )

        assert result["seconds"] is None
        assert result["tokens"]["input"] > 0
        assert result["cost"]["cloud_equivalent_usd"] is not None

    async def test_a_likely_cache_hit_is_free_and_not_counted(self):
        cache = SemanticCache(
            store=MemoryCacheStore(), embed=lambda t: [1.0, 0.0], threshold=0.9
        )
        qa = service(cache=cache)
        await qa.answer_question("What is the leave policy?")
        before = await cache.summary()

        result = await qa.estimate("What is the leave policy?")

        assert result["path"] == "cache_hit"
        assert result["cost"]["usd"]["expected"] == 0.0
        assert await cache.summary() == before

    async def test_an_abstention_is_free(self):
        qa = service(
            retriever=Retriever(relevance=0.01),
            confidence=ConfidenceFilter(min_relevance=0.5),
        )

        result = await qa.estimate("What is the leave policy?")

        assert result["path"] == "abstain"
        assert result["tokens"] is None


class TestEndpoint:
    async def test_returns_the_estimate(self, monkeypatch):
        from app.api import query as query_api
        from app.dependencies import get_qa_service
        from app.main import create_app

        monkeypatch.setattr(query_api, "get_client", lambda: Recorder())
        qa = service(history=GenerationHistory(client=FakeValkey()))
        app = create_app()
        app.dependency_overrides[get_qa_service] = lambda: qa
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/query/estimate", json={"question": "leave policy?"}
            )

        assert response.status_code == 200
        body = response.json()
        assert body["path"] == "generate"
        assert body["cost"]["basis"] == "local"
        assert body["seconds"] is None
