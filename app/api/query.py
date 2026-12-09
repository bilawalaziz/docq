import time
import uuid
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse
from app.api.schemas.query import (
    CacheSummary,
    QueryRequest,
    QueryResponse,
    TraceCostResponse,
)
from app.services.llm.base import LLMUnavailable
from app.services.qa import QAService
from app.core.logging import get_logger
from app.dependencies import get_qa_service, get_semantic_cache, require_auth
from langfuse import get_client, propagate_attributes


router = APIRouter(
    prefix="/query", tags=["Q&A"], dependencies=[Depends(require_auth)]
)
logger = get_logger(__name__)


# Optional: catch accidental trailing slash and redirect to /query
@router.post("/", include_in_schema=False)
async def redirect_trailing_slash(req: QueryRequest, request: Request):
    """Redirect POST /query/ to /query (avoid 307)."""
    return RedirectResponse(url="/query", status_code=308)


@router.get("/cost/{trace_id}", response_model=TraceCostResponse)
async def trace_cost(trace_id: str):
    """Billed cost of a previous answer, once Langfuse has costed the trace.

    Separate from the answer because Langfuse computes cost server-side after
    ingestion; blocking the answer on that round trip would add latency for a
    figure that is usually still null on the first ask.
    """
    from app.services.llm.langfuse_cost import fetch_trace_cost

    return TraceCostResponse(**fetch_trace_cost(trace_id))


@router.get("/cache", response_model=CacheSummary)
async def cache_summary():
    """Cumulative effect of the semantic cache since the counters were reset.

    The dollar figure covers only hits whose original generation had a known
    price. A hit on a self-hosted model still saves the tokens and the latency,
    and reporting those as a saving of $0 would understate it as badly as
    pricing them would overstate it — so both counts are returned.
    """
    cache = get_semantic_cache()
    if cache is None:
        return CacheSummary(enabled=False)
    return CacheSummary(enabled=True, **await cache.summary())


@router.delete("/cache", response_model=dict)
async def cache_clear():
    """Drop every cached answer. Counters are kept, so the hit rate stays
    comparable across a corpus reload."""
    cache = get_semantic_cache()
    if cache is None:
        return {"enabled": False, "removed": 0}
    return {"enabled": True, "removed": await cache.clear()}


@router.delete("/cache/{entry_id}", response_model=dict)
async def cache_invalidate(entry_id: str):
    """Drop one cached answer; a hit's stats carry its id."""
    cache = get_semantic_cache()
    if cache is None:
        return {"enabled": False, "removed": False}
    try:
        removed = await cache.invalidate(entry_id)
    except Exception:
        logger.warning("semantic cache invalidation failed", exc_info=True)
        raise HTTPException(status_code=503, detail="The cache is unavailable.")
    if not removed:
        raise HTTPException(status_code=404, detail="No cached answer with that id.")
    return {"enabled": True, "removed": True}


@router.post("", response_model=QueryResponse)
async def query_documents(
    req: QueryRequest,
    request: Request,
    qa_service: QAService = Depends(get_qa_service),
    claims: dict | None = Depends(require_auth),
):
    """
    Ask a question about the uploaded documents.
    Returns an answer with citations and retrieval sources.
    Trace is recorded in Langfuse.
    """

    langfuse = get_client()
    logger.info("!!!received redirected request!!!")
    trace_id = langfuse.create_trace_id()
    # The verified subject, not a client-supplied header, when auth is on.
    user_id = claims["sub"] if claims else request.headers.get("X-User-Id", "testuser")

    with langfuse.start_as_current_observation(
        trace_context={"trace_id": trace_id},
        name="docq-query",
        input=req.model_dump(),
        level="DEFAULT",
        metadata={
            "client_ip": request.client.host if request.client else "unknown",
            "user_id": user_id,
            "tags": ["docq"],
        },
    ) as span:
        with propagate_attributes(
            user_id=user_id,
            session_id=request.headers.get("X-Session-Id", str(uuid.uuid4())),
        ):
            try:
                # Get the current observation ID
                observation_id = langfuse.get_current_observation_id()
                logger.info(
                    f"!!!received redirected request with observation-id[{observation_id}]!!!"
                )
                start = time.time()
                doc_ids = (
                    [str(doc_id) for doc_id in req.document_ids]
                    if req.document_ids
                    else None
                )

                result = await qa_service.answer_question(
                    query=req.question,
                    top_k=req.top_k,
                    document_ids=doc_ids,
                    # Pass the span ID so the service can attach child spans
                    trace_id=observation_id,
                )

                elapsed = (time.time() - start) * 1000
                result["processing_time_ms"] = elapsed
                # Returned so the caller can ask Langfuse for the billed cost
                # once the trace has been ingested and costed.
                result["trace_id"] = trace_id

                # Update the root span with the final output
                span.update(output=result)
                langfuse.flush()  # send immediately

                return QueryResponse(**result)

            except LLMUnavailable as e:
                span.update(output={"error": str(e)}, level="ERROR", status_message="llm unavailable")
                langfuse.flush()
                raise HTTPException(
                    status_code=503,
                    detail=f"{e} Try again later.",
                )
            except Exception as e:
                logger.exception("query failed")
                span.update(
                    output={"error": str(e)}, level="ERROR", status_message="error"
                )
                langfuse.flush()
                raise HTTPException(
                    status_code=500,
                    detail="Internal server error while processing the query.",
                )
