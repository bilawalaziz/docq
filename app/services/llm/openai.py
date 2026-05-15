from openai import AsyncOpenAI
from app.services.llm.base import LLMProvider


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model: str):
        self._model = model
        self._client = AsyncOpenAI(api_key=api_key)

    async def generate(self, prompt, **kwargs):
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            **kwargs,
        )

        return response.choices[0].message.content

    @property
    def model_name(self):
        return self._model
