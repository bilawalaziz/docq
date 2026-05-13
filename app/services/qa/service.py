import os
import time
import ollama
from app.services.retrieval import HybridRetriever, VectorRetriever
from app.services.text_utils import clean_text
from app.config import settings
from app.core.logging import get_logger
from langfuse import observe, Langfuse

logger = get_logger(__name__)

if os.getenv("RETRIEVER", "hybrid").lower() == "vector":
    retriever = VectorRetriever()
else:
    retriever = HybridRetriever()


@observe
async def answer_question(
    query: str,
    top_k: int = 5,
    document_ids: list[str] = None,
    trace_id: str = None,
) -> dict:

    start = time.time()
    # Retrieve
    results = await retriever.retrieve(query, top_k=top_k, filter_doc_ids=document_ids)
    logger.info(
        f"DEBUG results type: {type(results)}, len: {len(results) if results else 0}, bool: {bool(results)}"
    )
    if not results:
        elapsed = (time.time() - start) * 1000
        return {
            "answer": "No relevant documents found.",
            "sources": [],
            "processing_time_ms": elapsed,
        }

    # Build context
    context = "\n\n".join(f"[Source: chunk {r.chunk_id}]\n{r.text}" for r in results)
    prompt = f"""You are a helpful assistant answering questions based on provided document excerpts.
If the answer cannot be found in the excerpts, say so.
Always cite the source chunk IDs when using information.

Context:
{context}

Question: {query}

Answer (with citations):"""

    # Call LLM
    with Langfuse().start_as_current_observation(
        as_type="generation",
        name="llm-answer",
        model=settings.ollama_model,
        input={"query": query, "context": context, "prompt": prompt[:500]},
    ) as gen_span:
        try:
            client = ollama.Client(host=settings.ollama_host)
            response = client.chat(
                model=settings.ollama_model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.0},
            )
            answer = response["message"]["content"]
            if gen_span:
                gen_span.update(output=answer)
        except Exception as e:
            logger.exception("ollama call failed")
            answer = "Sorry, the answer generation service is temporarily unavailable."
            if gen_span:
                gen_span.update(output=answer, status_message="error")
        finally:
            if gen_span:
                gen_span.end()

    elapsed = (time.time() - start) * 1000

    sources = [
        {
            "chunk_id": r.chunk_id,
            "score": r.score,
            "document_name": r.document_name,
            "text_preview": clean_text(r.text)[:300],
        }
        for r in results
    ]

    return {"answer": answer.strip(), "sources": sources, "processing_time_ms": elapsed}
