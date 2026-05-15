import time
import uuid
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse
from app.api.schemas.query import QueryRequest, QueryResponse
from app.services.qa import QAService
from app.core.logging import get_logger
from app.dependencies import get_qa_service
from langfuse import get_client, Langfuse, propagate_attributes


router = APIRouter(prefix="/query", tags=["Q&A"])
logger = get_logger(__name__)


# Optional: catch accidental trailing slash and redirect to /query
@router.post("/", include_in_schema=False)
async def redirect_trailing_slash(req: QueryRequest, request: Request):
    """Redirect POST /query/ to /query (avoid 307)."""
    return RedirectResponse(url="/query", status_code=308)


@router.post("", response_model=QueryResponse)
async def query_documents(
    req: QueryRequest, request: Request, qa_service: QAService = Depends(get_qa_service)
):
    """
    Ask a question about the uploaded documents.
    Returns an answer with citations and retrieval sources.
    Trace is recorded in Langfuse.
    """

    langfuse = get_client()
    logger.info("!!!received redirected request!!!")
    trace_id = Langfuse.create_trace_id()

    # Use the global Langfuse client – automatically reads env vars
    with langfuse.start_as_current_observation(
        trace_context={"trace_id": trace_id},
        name="docq-query",
        input=req.model_dump(),
        level="DEFAULT",
        metadata={
            "client_ip": request.client.host if request.client else "unknown",
            "user_id": "anonymous",
            "tags": ["docq"],
        },
    ) as span:
        with propagate_attributes(
            user_id="testuser",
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

                # Update the root span with the final output
                span.update(output=result)
                langfuse.flush()  # send immediately

                return QueryResponse(**result)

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
