import pytest

from evals.generation import OllamaJudge, evaluator_host, evaluator_model_name


class FakeSyncClient:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return {"response": "judged output"}


class FakeAsyncClient:
    def __init__(self):
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        return {"response": "async judged output"}


class TestEvaluatorSettings:
    def test_falls_back_to_the_serving_model(self, monkeypatch):
        from app.config import settings

        monkeypatch.setattr(settings, "eval_ollama_model", "")
        monkeypatch.setattr(settings, "ollama_model", "llama3.2:1b")

        assert evaluator_model_name() == "llama3.2:1b"

    def test_dedicated_judge_model_wins(self, monkeypatch):
        # These env vars existed but were undeclared on Settings, so they were
        # silently dropped and the judge always used a hardcoded model.
        from app.config import settings

        monkeypatch.setattr(settings, "eval_ollama_model", "mistral:latest")
        monkeypatch.setattr(settings, "ollama_model", "llama3.2:1b")

        assert evaluator_model_name() == "mistral:latest"

    def test_host_falls_back_to_the_serving_host(self, monkeypatch):
        from app.config import settings

        monkeypatch.setattr(settings, "eval_ollama_host", "")
        monkeypatch.setattr(settings, "ollama_host", "http://ollama:11434")

        assert evaluator_host() == "http://ollama:11434"


class TestOllamaJudge:
    def test_reports_a_namespaced_model_name(self):
        assert OllamaJudge(model="mistral").get_model_name() == "ollama/mistral"

    def test_load_model_returns_itself(self):
        judge = OllamaJudge(model="mistral")
        assert judge.load_model() is judge

    def test_generate_returns_the_response_text(self):
        judge = OllamaJudge(model="mistral", host="http://x")
        judge._client = FakeSyncClient()

        assert judge.generate("rate this") == "judged output"

    def test_generate_pins_temperature_to_zero(self):
        # A judge that varies run to run cannot be compared across runs.
        judge = OllamaJudge(model="mistral", host="http://x")
        judge._client = FakeSyncClient()

        judge.generate("rate this")

        assert judge._client.calls[0]["options"]["temperature"] == 0.0

    @pytest.mark.anyio
    async def test_async_generate_returns_the_response_text(self):
        judge = OllamaJudge(model="mistral", host="http://x")
        judge._async_client = FakeAsyncClient()

        assert await judge.a_generate("rate this") == "async judged output"


class TestLangfusePush:
    def test_failures_do_not_propagate(self, monkeypatch):
        # Evaluation results must survive the tracing backend being down.
        from app.config import settings
        from evals import generation

        monkeypatch.setattr(settings, "langfuse_enabled", True)

        def broken_get_client():
            raise RuntimeError("langfuse unreachable")

        monkeypatch.setattr("langfuse.get_client", broken_get_client)

        generation.push_scores_to_langfuse("trace-1", {"deepeval_faithfulness": 0.9})

    def test_skipped_when_disabled(self, monkeypatch):
        from app.config import settings
        from evals import generation

        monkeypatch.setattr(settings, "langfuse_enabled", False)

        def explode():
            raise AssertionError("should not build a client when disabled")

        monkeypatch.setattr("langfuse.get_client", explode)

        generation.push_scores_to_langfuse("trace-1", {"x": 1.0})
