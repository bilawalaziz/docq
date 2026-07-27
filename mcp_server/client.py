"""HTTP client for the DocQ API.

The MCP server is deliberately a separate process that speaks to DocQ over
HTTP rather than importing ``app``. Importing the application would drag
torch, sentence-transformers, chromadb and a database connection into a
process that a desktop MCP client spawns on demand — a multi-second, multi-
gigabyte start-up for something whose job is to forward a question.
"""

from typing import Any

import httpx


class DocQError(RuntimeError):
    """The API was reachable but refused or failed the request."""


class DocQClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        # Generation against a local model is slow, so the default timeout is
        # generous; a client that gives up at 30s would time out on answers
        # that were about to arrive.
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout,
            transport=self._transport,
        )

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        async with self._client() as client:
            try:
                response = await client.request(method, path, **kwargs)
            except httpx.RequestError as exc:
                raise DocQError(
                    f"Could not reach the DocQ API at {self._base_url}: {exc}"
                ) from exc

        if response.status_code >= 400:
            detail = _detail(response)
            raise DocQError(f"DocQ API returned {response.status_code}: {detail}")

        return response.json()

    async def list_documents(self) -> list[dict[str, Any]]:
        return await self._request("GET", "/documents")

    async def config(self) -> dict[str, Any]:
        return await self._request("GET", "/config")

    async def search(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "top_k": top_k}
        if document_ids:
            payload["document_ids"] = document_ids
        return await self._request("POST", "/search", json=payload)

    async def ask(
        self,
        question: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"question": question, "top_k": top_k}
        if document_ids:
            payload["document_ids"] = document_ids
        return await self._request("POST", "/query", json=payload)


def _detail(response: httpx.Response) -> str:
    """Surface FastAPI's error body when there is one.

    A validation failure carries the reason in the body; without this the
    calling model only sees "422" and cannot correct its own arguments.
    """
    try:
        body = response.json()
    except ValueError:
        return response.text[:400]
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])[:400]
    return str(body)[:400]
