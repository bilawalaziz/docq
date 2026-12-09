import re

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langfuse import get_client

from app.config import settings
from app.core.auth import (
    CognitoVerifier,
    InvalidTokenError,
    OidcVerifier,
    TokenVerifier,
)
from app.services.cache.semantic import SemanticCache
from app.services.cache.store import ValkeySearchCacheStore
from app.services.llm.base import LLMProvider
from app.services.llm.ollama import OllamaProvider
from app.services.guardrails import (
    build_context_guard,
    build_input_guard,
    build_output_guard,
)
from app.services.qa.estimate import GenerationHistory
from app.services.qa.confidence import ConfidenceFilter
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


_semantic_cache: SemanticCache | None = None


def get_semantic_cache() -> SemanticCache | None:
    """The shared answer cache, or None when it is switched off.

    Valkey-backed so every API worker sees the same entries; a process-local
    cache behind several workers would hit roughly one time in N and make the
    hit rate a function of the deployment rather than of the traffic.
    """
    global _semantic_cache
    if not settings.semantic_cache_enabled:
        return None
    if _semantic_cache is None:
        # Imported lazily: this pulls in the sentence-transformer, and the
        # module is imported by processes that never answer a question.
        from app.services.corpus import current_version
        from app.services.embeddings import (
            EMBEDDING_MODEL_NAME,
            embed_texts,
            embedding_dimension,
        )

        dim = embedding_dimension()
        _semantic_cache = SemanticCache(
            store=ValkeySearchCacheStore(
                url=semantic_cache_url(),
                index_name=cache_index_name(
                    settings.semantic_cache_index_name, EMBEDDING_MODEL_NAME, dim
                ),
                dim=dim,
            ),
            embed=lambda text: embed_texts([text])[0],
            threshold=settings.semantic_cache_threshold,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
            max_entries=settings.semantic_cache_max_entries,
            embedding_model=EMBEDDING_MODEL_NAME,
            corpus_version=current_version,
        )
    return _semantic_cache


def semantic_cache_url() -> str:
    if settings.semantic_cache_url:
        return settings.semantic_cache_url
    base, _, db = settings.myredis_url.rpartition("/")
    return f"{base}/1" if db.isdigit() else f"{settings.myredis_url.rstrip('/')}/1"


def cache_index_name(base: str, model: str, dim: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    return f"{base}_{slug}_{dim}"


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
            confidence_filter=ConfidenceFilter(
                min_relevance=settings.confidence_min_relevance,
                relative_floor=settings.confidence_relative_floor,
                max_chunks=settings.confidence_max_chunks,
            ),
            cache=get_semantic_cache(),
            history=GenerationHistory(),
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


_verifier: TokenVerifier | None = None


def get_verifier() -> TokenVerifier | None:
    global _verifier
    if not settings.auth_enabled:
        return None
    if _verifier is None:
        provider = settings.auth_provider.lower()
        if provider == "cognito":
            _verifier = CognitoVerifier(
                region=settings.cognito_region,
                user_pool_id=settings.cognito_user_pool_id,
                app_client_id=settings.cognito_app_client_id,
            )
        elif provider == "oidc":
            _verifier = OidcVerifier(
                issuer=settings.oidc_issuer,
                jwks_url=settings.oidc_jwks_url,
                audience=settings.oidc_audience,
                ca_file=settings.oidc_ca_file or None,
            )
        else:
            raise ValueError(f"Unsupported auth provider: {provider}")
    return _verifier


_bearer = HTTPBearer(auto_error=False)
_UNAUTHORIZED_HEADERS = {"WWW-Authenticate": "Bearer"}


def require_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    verifier: TokenVerifier | None = Depends(get_verifier),
) -> dict | None:
    # Sync on purpose: a JWKS cache miss blocks, so FastAPI runs this in its
    # threadpool rather than on the event loop.
    if verifier is None:
        return None
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Not authenticated",
            headers=_UNAUTHORIZED_HEADERS,
        )
    try:
        return verifier.verify(credentials.credentials)
    except InvalidTokenError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token",
            headers=_UNAUTHORIZED_HEADERS,
        )
