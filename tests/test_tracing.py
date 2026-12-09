import uuid
from contextlib import contextmanager

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel

from app.config import settings
from app.core import observability
from app.core.observability import mask_pii, query_scores
from app.services.guardrails import build_context_guard, build_input_guard, build_output_guard
from app.services.llm.base import LLMUnavailable
from app.services.llm.ollama import OllamaProvider
from app.services.llm.pricing import cloud_equivalent
from app.services.qa import qa_service as qa_module
from app.services.qa.qa_service import QAService
from app.services.qa.topics import OTHER, TopicClassifier, parse_topics

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Recorder:
    def __init__(self):
        self.observations = []
        self.span_updates = []
        self.scores = []

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        record = dict(kwargs)
        self.observations.append(record)

        scores = self.scores

        class Handle:
            trace_id = "a" * 32

            def update(self, **fields):
                record.update(fields)

            def score_trace(self, **fields):
                scores.append(fields)

        yield Handle()

    def create_score(self, **fields):
        self.scores.append(fields)

    def update_current_span(self, **kwargs):
        self.span_updates.append(kwargs)

    def create_trace_id(self):
        return uuid.uuid4().hex

    def flush(self):
        pass

    def named(self, name):
        return next(o for o in self.observations if o["name"] == name)


@pytest.fixture
def recorder(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(qa_module, "get_client", lambda: rec)
    return rec


class Chunk:
    text = "Employees get 16 weeks of paid parental leave."
    score = 0.9
    relevance = 0.8
    chunk_id = uuid.uuid4()
    document_id = uuid.uuid4()
    document_name = "handbook.pdf"


class Retriever:
    async def retrieve(self, query, top_k=5, filter_doc_ids=None):
        return [Chunk()]


class Prompts:
    def get_prompt(self, name):
        template = PromptTemplate.from_template("{context}\n\nQ: {query}")
        template.metadata = {}
        return template


class LLM:
    def __init__(self, fail=False, model="llama3.2:1b"):
        self.fail = fail
        self.model = model

    async def generate(self, prompt, **kwargs):
        if self.fail:
            raise ConnectionError("connection refused")
        usage = {"input": 100, "output": 5, "total": 105}
        return "Sixteen weeks.", usage, {"time_to_first_token_ms": 250.0}

    @property
    def model_name(self):
        return self.model


def service(llm=None):
    return QAService(
        retriever=Retriever(),
        prompt_manager=Prompts(),
        llm_provider=llm or LLM(),
        input_guard=build_input_guard(),
        output_guard=build_output_guard(),
        context_guard=build_context_guard(),
        provider_name="ollama",
    )


class TestMask:
    def test_redacts_identifiers_in_nested_data(self):
        data = {"question": "mail jane@example.com", "chunks": [{"text": "call jane@example.com"}]}

        masked = mask_pii(data=data)

        assert "jane@example.com" not in str(masked)
        assert masked["question"] == "mail [REDACTED_EMAIL]"

    def test_redacts_inside_models(self):
        class Row(BaseModel):
            text: str

        assert mask_pii(data=[Row(text="jane@example.com")]) == [{"text": "[REDACTED_EMAIL]"}]

    def test_leaves_other_values_alone(self):
        assert mask_pii(data={"top_k": 5, "ok": True, "none": None}) == {
            "top_k": 5,
            "ok": True,
            "none": None,
        }


class TestSwitch:
    def test_off_without_keys(self, monkeypatch):
        monkeypatch.setattr(settings, "langfuse_enabled", True)
        monkeypatch.setattr(settings, "langfuse_public_key", "")
        monkeypatch.setattr(settings, "langfuse_secret_key", "")
        assert observability.tracing_enabled() is False

    def test_off_when_disabled_even_with_keys(self, monkeypatch):
        monkeypatch.setattr(settings, "langfuse_enabled", False)
        monkeypatch.setattr(settings, "langfuse_public_key", "pk-lf-test")
        monkeypatch.setattr(settings, "langfuse_secret_key", "sk-lf-test")
        assert observability.tracing_enabled() is False


class TestPipelineTrace:
    async def test_each_step_has_its_own_typed_observation(self, recorder):
        await service().answer_question("What is the parental leave policy?")

        kinds = {o["name"]: o.get("as_type", "span") for o in recorder.observations}
        assert kinds == {
            "input-guard": "guardrail",
            "retrieve-context": "retriever",
            "apply-confidence-cutoff": "span",
            "context-guard": "guardrail",
            "generate-answer": "generation",
            "output-guard": "guardrail",
        }

    async def test_the_pipeline_input_is_the_question_not_every_argument(self, recorder):
        await service().answer_question("What is the leave policy?", top_k=3)

        assert recorder.span_updates[0]["input"] == {
            "question": "What is the leave policy?",
            "top_k": 3,
            "document_ids": None,
        }

    async def test_the_generation_carries_model_messages_and_usage(self, recorder):
        await service().answer_question("What is the parental leave policy?")

        generation = recorder.named("generate-answer")
        assert generation["model"] == "llama3.2:1b"
        assert generation["input"][0]["role"] == "user"
        assert generation["usage_details"] == {"input": 100, "output": 5, "total": 105}

    async def test_the_generation_records_time_to_first_token(self, recorder):
        await service().answer_question("What is the parental leave policy?")

        generation = recorder.named("generate-answer")
        assert generation["completion_start_time"] is not None
        assert generation["completion_start_time"].tzinfo is not None

    async def test_a_local_model_is_costed_as_its_cloud_twin(self, recorder):
        result = await service().answer_question("What is the parental leave policy?")

        generation = recorder.named("generate-answer")
        assert generation["cost_details"] == pytest.approx({"input": 1e-5, "output": 5e-7})
        assert generation["metadata"]["cost_basis"] == "cloud-equivalent"
        assert result["stats"]["cost"]["usd"] == 0.0
        assert result["stats"]["cost"]["cloud_equivalent"]["usd"] == pytest.approx(1.05e-5)

    async def test_a_local_model_without_a_twin_has_no_cost(self, recorder):
        result = await service(LLM(model="phi3:mini")).answer_question("What is the policy?")

        assert recorder.named("generate-answer")["cost_details"] is None
        assert result["stats"]["cost"]["cloud_equivalent"] is None

    async def test_retrieval_shows_ranking_not_full_text(self, recorder):
        await service().answer_question("What is the parental leave policy?", top_k=3)

        retrieval = recorder.named("retrieve-context")
        assert retrieval["input"] == {
            "query": "What is the parental leave policy?",
            "top_k": 3,
            "document_ids": None,
        }
        [row] = retrieval["output"]
        assert row["document"] == "handbook.pdf"
        assert "text" not in row

    async def test_a_failed_generation_is_an_error_observation(self, recorder):
        with pytest.raises(LLMUnavailable):
            await service(LLM(fail=True)).answer_question("What is the policy?")

        generation = recorder.named("generate-answer")
        assert generation["level"] == "ERROR"
        assert "connection refused" in generation["status_message"]

    async def test_a_guard_finding_is_a_warning(self, recorder):
        await service().answer_question("Policy for jane@example.com?")

        guard = recorder.named("input-guard")
        assert guard["level"] == "WARNING"
        assert guard["output"]["violations"] == ["redacted email"]

    async def test_cache_steps_are_traced_when_the_cache_is_on(self, recorder):
        from app.services.cache.semantic import SemanticCache
        from app.services.cache.store import MemoryCacheStore

        qa = service()
        qa.cache = SemanticCache(
            store=MemoryCacheStore(), embed=lambda t: [1.0, 0.0], embedding_model="test-embed"
        )

        await qa.answer_question("What is the parental leave policy?")

        assert recorder.named("embed-question")["as_type"] == "embedding"
        assert recorder.named("embed-question")["model"] == "test-embed"
        assert recorder.named("lookup-semantic-cache")["as_type"] == "retriever"
        assert recorder.named("lookup-semantic-cache")["output"]["status"] == "miss"
        assert any(o["name"] == "store-in-semantic-cache" for o in recorder.observations)


class TestQueryRoot:
    async def test_root_has_the_question_and_no_request_details(self, monkeypatch):
        from app.api import query as query_api
        from app.dependencies import get_qa_service
        from app.main import create_app

        rec = Recorder()
        monkeypatch.setattr(query_api, "get_client", lambda: rec)

        class Service:
            async def answer_question(self, **kwargs):
                return {"answer": "Sixteen weeks.", "sources": [], "processing_time_ms": 1.0}

        app = create_app()
        app.dependency_overrides[get_qa_service] = lambda: Service()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/query", json={"question": "leave policy?"})

        assert response.status_code == 200
        root = recorder_root = rec.named("answer-query")
        assert root["input"] == {"question": "leave policy?", "top_k": 5, "document_ids": None}
        assert root["output"] == "Sixteen weeks."
        assert "client_ip" not in str(recorder_root.get("metadata"))
        assert "trace_context" not in root
        assert response.json()["trace_id"] == "a" * 32


class TestCloudEquivalent:
    def test_prices_per_million_tokens(self):
        twin = cloud_equivalent("llama3.2:1b", 1_000_000, 1_000_000)
        assert twin["usd"] == pytest.approx(0.20)
        assert twin["priced_as"] == "Bedrock Llama 3.2 1B Instruct"

    def test_unknown_model_has_none(self):
        assert cloud_equivalent("phi3:mini", 10, 10) is None

    def test_ollama_reports_time_to_first_token(self):
        provider = OllamaProvider.__new__(OllamaProvider)
        _, metadata = provider.extract_ollama_usage_metadata(
            {"load_duration": 20_000_000, "prompt_eval_duration": 300_000_000}
        )
        assert metadata["time_to_first_token_ms"] == pytest.approx(320.0)


class TestScores:
    def _result(self, **stats):
        return {"answer": "x", "sources": [{"chunk_id": "c"}], "stats": stats}

    def test_answer_signals(self):
        scores = query_scores(
            self._result(
                guards={"input": ["redacted email"], "context": [], "output": []},
                cache={"status": "miss"},
                confidence={"top_relevance": 0.7},
            )
        )
        assert scores == [
            ("returned_sources", 1.0, "BOOLEAN"),
            ("guardrail_triggered", 1.0, "BOOLEAN"),
            ("cache_hit", 0.0, "BOOLEAN"),
            ("retrieval_top_relevance", 0.7, "NUMERIC"),
        ]

    def test_no_cache_score_when_the_cache_is_off(self):
        names = [s[0] for s in query_scores(self._result(cache={"status": "disabled"}))]
        assert "cache_hit" not in names

    def test_blocked_or_sourceless_is_not_answered(self):
        assert query_scores({"answer": "x", "sources": [], "stats": None})[0] == (
            "returned_sources",
            0.0,
            "BOOLEAN",
        )
        blocked = {"answer": "x", "sources": [{"c": 1}], "blocked": True}
        assert query_scores(blocked)[0][1] == 0.0


class TestTopics:
    def _embed(self, texts):
        table = {"containers": [1.0, 0.0], "databases": [0.0, 1.0]}
        return [table.get(t, [0.9, 0.1] if "ECS" in t else [-1.0, -1.0]) for t in texts]

    def test_nearest_label(self):
        classifier = TopicClassifier(["containers", "databases"], self._embed, 0.3)
        topic, similarity = classifier.classify("ECS or EKS?")
        assert topic == "containers"
        assert similarity > 0.9

    def test_records_the_label_without_its_hint(self):
        classifier = TopicClassifier(["containers (ECS, EKS)", "databases"], self._embed, 0.3)
        table = {"containers (ECS, EKS)": [1.0, 0.0]}
        classifier.embed = lambda texts: [table.get(t) or self._embed([t])[0] for t in texts]
        assert classifier.classify("ECS or EKS?")[0] == "containers"

    def test_commas_inside_hints_do_not_split_a_label(self):
        assert parse_topics("containers (ECS, EKS), storage, databases (RDS, Aurora)") == [
            "containers (ECS, EKS)",
            "storage",
            "databases (RDS, Aurora)",
        ]

    def test_below_threshold_is_other(self):
        classifier = TopicClassifier(["containers", "databases"], self._embed, 0.3)
        assert classifier.classify("what is lunch?")[0] == OTHER


class TestFeedback:
    async def _post(self, monkeypatch, body):
        from app.api import query as query_api
        from app.main import create_app

        rec = Recorder()
        monkeypatch.setattr(query_api, "get_client", lambda: rec)
        transport = ASGITransport(app=create_app())
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/query/feedback", json=body)
        return response, rec

    async def test_thumbs_down_is_a_boolean_score_on_the_trace(self, monkeypatch):
        response, rec = await self._post(
            monkeypatch,
            {"trace_id": "b" * 32, "helpful": False, "comment": "wrong, ask jane@example.com"},
        )

        assert response.status_code == 200
        [score] = rec.scores
        assert score["trace_id"] == "b" * 32
        assert score["score_id"] == "user_feedback-" + "b" * 32
        assert (score["name"], score["value"], score["data_type"]) == ("user_feedback", 0, "BOOLEAN")
        assert "jane@example.com" not in score["comment"]

    async def test_rejects_a_malformed_trace_id(self, monkeypatch):
        response, rec = await self._post(monkeypatch, {"trace_id": "nope", "helpful": True})

        assert response.status_code == 422
        assert rec.scores == []
