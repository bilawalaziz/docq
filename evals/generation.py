"""Answer-quality evaluation, run after retrieval has been measured separately.

Retrieval metrics tell you whether the right context was found; these tell you
what the model did with it. Running them in that order matters, because a low
faithfulness score caused by missing context is a retrieval problem wearing a
generation problem's clothes.

Both judges run against local Ollama rather than a hosted API, so evaluation
does not send document text off the machine.
"""

import math
from dataclasses import dataclass, field

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class GenerationScores:
    item_id: str
    question: str
    answer: str
    scores: dict[str, float] = field(default_factory=dict)
    error: str | None = None


def evaluator_model_name() -> str:
    return settings.eval_ollama_model or settings.ollama_model


def evaluator_host() -> str:
    return settings.eval_ollama_host or settings.ollama_host


class OllamaJudge:
    """DeepEval judge backed by local Ollama.

    DeepEval defaults to OpenAI, which would both cost money and send context
    off-machine; this keeps evaluation local like the rest of the stack.
    """

    def __init__(self, model: str | None = None, host: str | None = None):
        self.model = model or evaluator_model_name()
        self.host = host or evaluator_host()
        self._client = None
        self._async_client = None

    def load_model(self):
        return self

    def get_model_name(self) -> str:
        return f"ollama/{self.model}"

    @property
    def client(self):
        if self._client is None:
            import ollama

            self._client = ollama.Client(host=self.host)
        return self._client

    @property
    def async_client(self):
        if self._async_client is None:
            import ollama

            self._async_client = ollama.AsyncClient(host=self.host)
        return self._async_client

    def generate(self, prompt: str, *args, **kwargs) -> str:
        response = self.client.generate(
            model=self.model, prompt=prompt, options={"temperature": 0.0}
        )
        return response["response"]

    async def a_generate(self, prompt: str, *args, **kwargs) -> str:
        response = await self.async_client.generate(
            model=self.model, prompt=prompt, options={"temperature": 0.0}
        )
        return response["response"]


def build_deepeval_judge():
    """Wrap OllamaJudge in DeepEval's base class, imported lazily."""
    from deepeval.models.base_model import DeepEvalBaseLLM

    class _Judge(OllamaJudge, DeepEvalBaseLLM):
        pass

    return _Judge()


async def score_with_deepeval(
    item_id: str, question: str, answer: str, contexts: list[str]
) -> GenerationScores:
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    result = GenerationScores(item_id=item_id, question=question, answer=answer)
    try:
        judge = build_deepeval_judge()
        test_case = LLMTestCase(
            input=question, actual_output=answer, retrieval_context=contexts
        )
        for name, metric in (
            ("deepeval_faithfulness", FaithfulnessMetric(model=judge)),
            ("deepeval_answer_relevancy", AnswerRelevancyMetric(model=judge)),
        ):
            metric.measure(test_case)
            score = metric.score
            if score is not None and not math.isnan(score):
                result.scores[name] = float(score)
    except Exception as exc:
        result.error = str(exc)
        logger.warning("deepeval scoring failed", item=item_id, error=str(exc))
    return result


def push_scores_to_langfuse(trace_id: str, scores: dict[str, float]) -> None:
    """Record scores against a trace, never failing the evaluation if it errors.

    Scores are named distinctly from the Ragas ones so both judges can be
    compared side by side on the same trace.
    """
    if not settings.langfuse_enabled:
        return
    try:
        from langfuse import get_client

        client = get_client()
        for name, value in scores.items():
            client.create_score(trace_id=trace_id, name=name, value=value)
        client.flush()
    except Exception as exc:
        logger.warning("could not push scores to langfuse", error=str(exc))
