from langfuse import get_client

from app.config import settings
from app.services.llm.base import LLMProvider
from app.services.llm.ollama import OllamaProvider
from app.services.guardrails import (
    build_context_guard,
    build_input_guard,
    build_output_guard,
)
from app.services.qa.prompt_manager import PromptManager
from app.services.qa.prompt_service import PromptService
from app.services.qa.qa_service import QAService
from app.services.retrieval.base import RetrieverProtocol
from app.services.retrieval.hybrid import HybridRetriever
from app.services.retrieval.vector import VectorRetriever


_retriever: RetrieverProtocol | None = None


def get_retriever() -> RetrieverProtocol:
    global _retriever
    if _retriever is None:
        retriever_type = settings.retriever.lower()
        if retriever_type == "vector":
            _retriever = VectorRetriever()
        elif retriever_type == "hybrid":
            _retriever = HybridRetriever()
        elif retriever_type == "chroma":
            from app.services.retrieval.chroma import ChromaRetriever

            _retriever = ChromaRetriever()
        else:
            raise ValueError(f"Unsupported retriever: {retriever_type}")
    return _retriever


_llm_provider: LLMProvider | None = None


def get_llm_provider() -> LLMProvider:
    global _llm_provider
    if _llm_provider is None:
        provider_name = settings.llm_provider.lower()
        if provider_name == "ollama":
            _llm_provider = OllamaProvider(
                host=settings.ollama_host,
                model=settings.ollama_model,
            )
        elif provider_name == "openai":
            from app.services.llm.openai import OpenAIProvider

            _llm_provider = OpenAIProvider(
                api_key=settings.openai_api_key,
                model=settings.openai_model,
            )
        elif provider_name == "bedrock":
            from app.services.llm.bedrock import BedrockProvider

            _llm_provider = BedrockProvider(model_id=settings.bedrock_model_id)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider_name}")
    return _llm_provider


_prompt_manager: PromptManager | None = None


def get_prompt_manager() -> PromptManager:
    global _prompt_manager
    if _prompt_manager is None:
        _prompt_manager = PromptManager(
            dir=settings.prompts_dir,
            langfuse_client=get_client()
            if settings.prompt_source == "langfuse"
            else None,
        )
    return _prompt_manager


_qa_service: QAService | None = None


def get_qa_service() -> QAService:
    global _qa_service
    if _qa_service is None:
        _qa_service = QAService(
            retriever=get_retriever(),
            prompt_manager=get_prompt_manager(),
            llm_provider=get_llm_provider(),
            input_guard=(
                build_input_guard(settings.max_query_chars)
                if settings.guardrails_enabled
                else None
            ),
            output_guard=build_output_guard() if settings.guardrails_enabled else None,
            context_guard=(
                build_context_guard() if settings.guardrails_enabled else None
            ),
            provider_name=settings.llm_provider,
            input_price_per_mtok=settings.llm_input_price_per_mtok,
            output_price_per_mtok=settings.llm_output_price_per_mtok,
        )
    return _qa_service


_prompt_service: PromptService | None = None


def get_prompt_service() -> PromptService:
    global _prompt_service
    if _prompt_service is None:
        _prompt_service = PromptService(
            retriever=get_retriever(), prompt_manager=get_prompt_manager()
        )
    return _prompt_service
