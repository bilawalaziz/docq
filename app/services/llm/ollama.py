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
        return response["response"]

    @property
    def model_name(self):
        return self._model
