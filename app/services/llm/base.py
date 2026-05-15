from abc import ABC, abstractmethod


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
