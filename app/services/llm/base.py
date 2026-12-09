from abc import ABC, abstractmethod


class LLMUnavailable(Exception):
    """The model could not produce an answer: unreachable, timed out or erroring."""

    def __init__(self, model: str):
        super().__init__(f"The language model ({model}) is unavailable.")
        self.model = model


class LLMProvider(ABC):
    """abstract llm provider class"""

    @abstractmethod
    async def generate(self, prompt: str, **kwargs):
        """geberates llm request and resturns response"""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """return name of current model"""
