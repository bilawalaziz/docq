"""RAG request path against real Valkey and the real embedding model."""

import os
import uuid

import pytest
from langchain_core.prompts import PromptTemplate

from app.services.cache.semantic import SemanticCache
from app.services.cache.store import ValkeySearchCacheStore
from app.services.llm.base import LLMUnavailable
from app.services.qa.qa_service import QAService

URL = os.environ.get("VALKEY_TEST_URL")

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(not URL, reason="VALKEY_TEST_URL not set (needs valkey-bundle)"),
]


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Chunk:
    text = "Employees get 16 weeks of paid parental leave."
    score = 0.9
    relevance = 0.8
    chunk_id = "c1"
    document_id = "d1"
    document_name = "handbook.pdf"


class Retriever:
    calls = 0

    async def retrieve(self, query, top_k=5, filter_doc_ids=None):
        self.calls += 1
        return [Chunk()]


class Prompts:
    def get_prompt(self, name):
        t = PromptTemplate.from_template("{context}\n\nQ: {query}")
        t.metadata = {}
        return t


class LLM:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    async def generate(self, prompt, **kwargs):
        self.calls += 1
        if self.fail:
            raise ConnectionError("Failed to connect to Ollama.")
        return "Sixteen weeks, paid.", {"input": 100, "output": 5, "total": 105}, {}

    @property
    def model_name(self):
        return "llama3.2:1b"


class Version:
    value = 0

    async def __call__(self):
        return self.value


@pytest.fixture
async def store():
    name = f"test_rag_{uuid.uuid4().hex[:8]}"
    s = ValkeySearchCacheStore(url=URL, index_name=name, dim=384)
    yield s
    client = s._connect()
    async for key in client.scan_iter(match=f"docq:sc:{name}:*"):
        await client.delete(key)
    await client.execute_command("FT.DROPINDEX", name)
    await client.aclose()


def service(store, llm=None, version=None, threshold=0.9):
    from app.services.embeddings import embed_texts

    cache = SemanticCache(
        store=store,
        embed=lambda t: embed_texts([t])[0],
        threshold=threshold,
        embedding_model="all-MiniLM-L6-v2",
        corpus_version=version or Version(),
    )
    return QAService(
        retriever=Retriever(),
        prompt_manager=Prompts(),
        llm_provider=llm or LLM(),
        provider_name="ollama",
        cache=cache,
    )


Q = "What is the parental leave policy?"
PARAPHRASE = "What's the policy on parental leave?"


async def test_first_request_runs_rag_and_is_cached_then_a_paraphrase_hits(store):
    llm = LLM()
    qa = service(store, llm)

    first = await qa.answer_question(Q)
    second = await qa.answer_question(PARAPHRASE)

    assert first["stats"]["cache"]["status"] == "miss"
    assert second["stats"]["cache"]["status"] == "hit"
    assert second["answer"] == first["answer"]
    assert second["stats"]["cache"]["matched_question"] == Q
    assert llm.calls == 1 and qa.retriever.calls == 1


async def test_a_different_question_runs_rag(store):
    llm = LLM()
    qa = service(store, llm)
    await qa.answer_question(Q)

    result = await qa.answer_question("How many vacation days do I get?")

    assert result["stats"]["cache"]["status"] == "miss"
    assert llm.calls == 2


async def test_below_the_threshold_runs_rag(store):
    # The paraphrase scores 0.964; 0.99 turns it away.
    llm = LLM()
    qa = service(store, llm, threshold=0.99)
    await qa.answer_question(Q)

    result = await qa.answer_question(PARAPHRASE)

    assert result["stats"]["cache"]["status"] == "miss"
    assert llm.calls == 2


async def test_a_new_library_version_does_not_reuse_answers(store):
    version = Version()
    llm = LLM()
    qa = service(store, llm, version=version)
    await qa.answer_question(Q)

    version.value += 1
    result = await qa.answer_question(Q)

    assert result["stats"]["cache"]["status"] == "miss"
    assert llm.calls == 2


async def test_scopes_do_not_share_entries(store):
    # Documents have no owner yet; checks the store keeps scopes apart.
    from app.services.cache.semantic import namespace_for
    from app.services.embeddings import embed_texts

    cache = SemanticCache(store=store, embed=lambda t: embed_texts([t])[0])
    a = namespace_for("m", "p", 5, None, scope="tenant-a")
    b = namespace_for("m", "p", 5, None, scope="tenant-b")
    await cache.remember(a, Q, "tenant A's answer", [], 10, None, "local")

    assert await cache.lookup(b, Q) is None
    assert (await cache.lookup(a, Q)).answer == "tenant A's answer"


async def test_an_unreachable_cache_does_not_stop_the_answer():
    dead = ValkeySearchCacheStore(url="redis://127.0.0.1:1/1", index_name="x", dim=384)
    llm = LLM()
    qa = service(dead, llm)

    result = await qa.answer_question(Q)

    assert result["answer"] == "Sixteen weeks, paid."
    assert result["stats"]["cache"]["status"] == "bypass"


async def test_a_failing_write_still_returns_the_answer(store):
    async def refuse(*args, **kwargs):
        raise ConnectionError("write refused")

    store.add = refuse
    qa = service(store)

    result = await qa.answer_question(Q)

    assert result["answer"] == "Sixteen weeks, paid."


async def test_a_failed_generation_is_not_cached(store):
    qa = service(store, LLM(fail=True))
    with pytest.raises(LLMUnavailable):
        await qa.answer_question(Q)

    healthy = service(store, LLM())
    result = await healthy.answer_question(Q)

    assert result["stats"]["cache"]["status"] == "miss"
