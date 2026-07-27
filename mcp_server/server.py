"""An MCP server over a private DocQ corpus.

Four tools, and the split between two of them is the design decision worth
noting: ``search_documents`` returns retrieved chunks and ``ask_documents``
returns a generated answer. An MCP client is itself a model, so making it ask
DocQ's LLM for prose and then reasoning over that prose costs a generation and
throws away the evidence. Retrieval-only is the better default; the answer tool
is there for when the caller wants DocQ's own prompt and citations.
"""

import os

from mcp.server.fastmcp import FastMCP

from mcp_server.client import DocQClient

mcp = FastMCP("docq")

_client: DocQClient | None = None


def get_client() -> DocQClient:
    global _client
    if _client is None:
        _client = DocQClient(
            base_url=os.environ.get("DOCQ_API_URL", "http://localhost:8000"),
            timeout=float(os.environ.get("DOCQ_TIMEOUT", "120")),
        )
    return _client


def _blocked_message(result: dict) -> str:
    violations = ", ".join(result.get("violations") or []) or "unspecified"
    return (
        "DocQ's input guard rejected this request "
        f"({violations}). Rephrase the question rather than retrying it."
    )


def _format_chunks(result: dict) -> str:
    if result.get("blocked"):
        return _blocked_message(result)

    chunks = result.get("chunks") or []
    if not chunks:
        return "No chunks matched. The corpus may not cover this topic."

    lines = [f"{len(chunks)} chunk(s) retrieved:\n"]
    for i, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[{i}] {chunk.get('document_name') or 'unknown document'} "
            f"· chunk {chunk.get('chunk_id')} · score {chunk.get('score'):.3f}\n"
            f"{chunk.get('text', '').strip()}\n"
        )
    return "\n".join(lines)


def _format_answer(result: dict) -> str:
    if result.get("blocked"):
        return _blocked_message(result)

    parts = [result.get("answer", "").strip()]
    sources = result.get("sources") or []
    if sources:
        parts.append("\nSources:")
        for source in sources:
            parts.append(
                f"- {source.get('document_name') or 'unknown document'} "
                f"(chunk {source.get('chunk_id')}, score {source.get('score'):.3f})"
            )
    return "\n".join(parts)


@mcp.tool()
async def list_documents() -> str:
    """List the documents in the DocQ corpus.

    Returns each document's id, filename and ingestion status. Use the ids with
    the document_ids argument of search_documents or ask_documents to restrict
    a query to a subset. Documents whose status is not "completed" are not yet
    searchable.
    """
    documents = await get_client().list_documents()
    if not documents:
        return "The corpus is empty. Upload a PDF to DocQ first."

    lines = [f"{len(documents)} document(s):\n"]
    for doc in documents:
        line = f"- {doc.get('filename')} · id {doc.get('id')} · {doc.get('status')}"
        if doc.get("error_message"):
            line += f" · error: {doc['error_message']}"
        lines.append(line)
    return "\n".join(lines)


@mcp.tool()
async def search_documents(
    query: str,
    top_k: int = 5,
    document_ids: list[str] | None = None,
) -> str:
    """Retrieve passages from the DocQ corpus without generating an answer.

    Prefer this over ask_documents: it returns the source passages so you can
    reason over the evidence yourself and quote it accurately. top_k is capped
    at 20 by the API. Pass document_ids from list_documents to narrow the
    search.
    """
    result = await get_client().search(query, top_k=top_k, document_ids=document_ids)
    return _format_chunks(result)


@mcp.tool()
async def ask_documents(
    question: str,
    top_k: int = 5,
    document_ids: list[str] | None = None,
) -> str:
    """Ask DocQ to answer a question over the corpus with its own model.

    Use this when DocQ's configured model, prompt and guardrails should
    produce the answer — for example to compare its output against your own.
    For most purposes search_documents is the better tool, because it hands
    back the evidence instead of a summary of it.
    """
    result = await get_client().ask(question, top_k=top_k, document_ids=document_ids)
    return _format_answer(result)


@mcp.tool()
async def describe_retrieval_config() -> str:
    """Report which retrieval and generation stack is currently serving DocQ.

    Retriever, reranker, LLM provider and model are process-level settings, so
    an answer cannot be interpreted without them.
    """
    config = await get_client().config()
    return "\n".join(f"- {key}: {value}" for key, value in config.items())


def main() -> None:
    mcp.run(transport=os.environ.get("DOCQ_MCP_TRANSPORT", "stdio"))


if __name__ == "__main__":
    main()
