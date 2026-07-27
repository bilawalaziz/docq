from openai import AsyncOpenAI

from app.core.logging import get_logger
from app.services.llm.base import LLMProvider

logger = get_logger(__name__)


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model: str):
        self._model = model
        self._client = AsyncOpenAI(api_key=api_key)

    async def generate(self, prompt, **kwargs):
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            **kwargs,
        )
        answer = response.choices[0].message.content
        usage, metadata = self.extract_openai_usage_metadata(response)
        return answer, usage, metadata

    def extract_openai_usage_metadata(self, response) -> tuple[dict, dict]:
        """Match the (usage, metadata) shape the other providers return.

        QAService unpacks three values from generate(), so a provider returning
        a bare string breaks the whole answer path rather than just the stats.
        """
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0

        usage_details = {
            "input": prompt_tokens,
            "output": completion_tokens,
            "total": getattr(usage, "total_tokens", 0)
            or (prompt_tokens + completion_tokens),
        }
        metadata = {
            "done_reason": (
                response.choices[0].finish_reason if response.choices else None
            ),
        }
        logger.info(f"LLM USAGE: [{usage_details}]")
        return usage_details, metadata

    @property
    def model_name(self):
        return self._model
