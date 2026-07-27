from fastapi import APIRouter

from app.config import settings

router = APIRouter(tags=["system"])


@router.get("/config")
async def get_config():
    """Report the active retrieval and generation configuration.

    These are process-level settings rather than per-request options, so a
    client otherwise has no way to know which stack produced an answer.
    """
    return {
        "retriever": settings.retriever,
        "reranker_model": settings.reranker_model or None,
        "reranker_candidate_multiplier": settings.reranker_candidate_multiplier,
        "llm_provider": settings.llm_provider,
        "llm_model": {
            "ollama": settings.ollama_model,
            "openai": settings.openai_model,
            "bedrock": settings.bedrock_model_id,
        }.get(settings.llm_provider.lower()),
        "prompt_source": settings.prompt_source,
        "chroma_enabled": settings.chroma_enabled,
    }
