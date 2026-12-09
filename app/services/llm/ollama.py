import ollama
from app.core.logging import get_logger
from app.services.llm.base import LLMProvider

logger = get_logger(__name__)


class OllamaProvider(LLMProvider):
    def __init__(self, host: str, model: str):
        self.host = host
        self._model = model
        self._client = ollama.AsyncClient(host=host)

    async def generate(self, prompt, **kwargs):

        response = await self._client.generate(
            model=self._model,
            prompt=prompt,
            options={"temperature": 0.0, **kwargs},
        )
        answer = response["response"]
        usage, metadata = self.extract_ollama_usage_metadata(response)
        return answer, usage, metadata

    def extract_ollama_usage_metadata(self, response: dict) -> tuple[dict, dict]:
        prompt_tokens = response.get("prompt_eval_count", 0)
        completion_tokens = response.get("eval_count", 0)

        usage_details = {
            "input": prompt_tokens,
            "output": completion_tokens,
            "total": prompt_tokens + completion_tokens,
        }
        # cost_details={},

        metadata = {
            # Not streamed, so the first token is due once the model is loaded
            # and the prompt evaluated.
            "time_to_first_token_ms": (
                response.get("load_duration", 0)
                + response.get("prompt_eval_duration", 0)
            )
            / 1_000_000,
            "done_reason": response.get("done_reason"),
            "total_duration_ms": response.get("total_duration", 0) / 1_000_000,
            "prompt_eval_duration_ms": response.get("prompt_eval_duration", 0)
            / 1_000_000,
            "eval_duration_ms": response.get("eval_duration", 0) / 1_000_000,
            "load_duration_ms": response.get("load_duration", 0) / 1_000_000,
        }
        logger.info(f"LLM USAGE: [{usage_details}]")

        return usage_details, metadata

    @property
    def model_name(self):
        return self._model
