import uuid

import chromadb
import pytest

from app.services.retrieval.chroma import ChromaRetriever

DOC_ID = str(uuid.uuid4())
CHUNK_A = str(uuid.uuid4())
CHUNK_B = str(uuid.uuid4())


@pytest.fixture
def collection():
    client = chromadb.EphemeralClient()
    coll = client.create_collection(
        name=f"chunks_{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"}
    )
    coll.add(
        ids=[CHUNK_A, CHUNK_B],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        documents=["chunk about cats", "chunk about spreadsheets"],
        metadatas=[
            {"document_id": DOC_ID, "chunk_index": 0, "source": "a.pdf"},
            {"document_id": DOC_ID, "chunk_index": 1, "source": "a.pdf"},
        ],
    )
    return coll


@pytest.fixture
def retriever(collection, monkeypatch):
    monkeypatch.setattr(
        "app.services.retrieval.chroma.embed_texts", lambda texts: [[1.0, 0.0, 0.0]]
    )

    async def no_document_lookup(self, chunks):
        return None

    monkeypatch.setattr(ChromaRetriever, "_attach_document_names", no_document_lookup)
    return ChromaRetriever(collection=collection)


@pytest.mark.anyio
async def test_retrieve_ranks_nearest_chunk_first(retriever):
    results = await retriever.retrieve("tell me about cats", top_k=2)

    assert [r.chunk_id for r in results] == [CHUNK_A, CHUNK_B]
    assert results[0].text == "chunk about cats"
    assert results[0].document_id == DOC_ID


@pytest.mark.anyio
async def test_retrieve_respects_top_k(retriever):
    results = await retriever.retrieve("tell me about cats", top_k=1)

    assert len(results) == 1


@pytest.mark.anyio
async def test_scores_stay_within_chunk_result_bounds(retriever):
    results = await retriever.retrieve("tell me about cats", top_k=2)

    assert all(0.0 <= r.score <= 1.0 for r in results)
    assert results[0].score > results[1].score


@pytest.mark.anyio
async def test_empty_collection_returns_empty_list(monkeypatch):
    client = chromadb.EphemeralClient()
    empty = client.create_collection(name=f"empty_{uuid.uuid4().hex}")
    monkeypatch.setattr(
        "app.services.retrieval.chroma.embed_texts", lambda texts: [[1.0, 0.0, 0.0]]
    )

    results = await ChromaRetriever(collection=empty).retrieve("anything", top_k=5)

    assert results == []
