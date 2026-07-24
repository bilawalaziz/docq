import pytest

from app.services.retrieval.base import ChunkResult
from evals.cohere_reranker import CohereReranker, CohereRerankerError


def chunk(chunk_id, text, score=0.5):
    return ChunkResult(chunk_id=chunk_id, text=text, score=score, document_id="d1")


class FakeResult:
    def __init__(self, index, relevance_score):
        self.index = index
        self.relevance_score = relevance_score


class FakeResponse:
    def __init__(self, results):
        self.results = results


class FakeCohereClient:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def rerank(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(self.results)


class TestCohereReranker:
    def test_reorders_by_relevance_score(self):
        client = FakeCohereClient([FakeResult(2, 0.9), FakeResult(0, 0.4), FakeResult(1, 0.1)])
        reranker = CohereReranker(client=client)
        chunks = [chunk("a", "one"), chunk("b", "two"), chunk("c", "three")]

        result = reranker.rerank("q", chunks)

        assert [c.chunk_id for c in result] == ["c", "a", "b"]
        assert [c.score for c in result] == [0.9, 0.4, 0.1]

    def test_sends_chunk_text_as_documents(self):
        client = FakeCohereClient([FakeResult(0, 1.0)])
        CohereReranker(client=client).rerank("what is x?", [chunk("a", "body text")])

        assert client.calls[0]["query"] == "what is x?"
        assert client.calls[0]["documents"] == ["body text"]

    def test_requests_all_chunks_back(self):
        # Truncation is the harness's job, so the full ranking must come back.
        client = FakeCohereClient([FakeResult(i, 1.0) for i in range(3)])
        chunks = [chunk("a", "1"), chunk("b", "2"), chunk("c", "3")]

        CohereReranker(client=client).rerank("q", chunks)

        assert client.calls[0]["top_n"] == 3

    def test_empty_input_makes_no_api_call(self):
        client = FakeCohereClient([])

        assert CohereReranker(client=client).rerank("q", []) == []
        assert client.calls == []

    def test_missing_api_key_fails_with_a_clear_message(self, monkeypatch):
        monkeypatch.delenv("COHERE_API_KEY", raising=False)
        reranker = CohereReranker()

        with pytest.raises(CohereRerankerError, match="COHERE_API_KEY"):
            reranker.rerank("q", [chunk("a", "text")])

    def test_scores_stay_within_the_chunk_result_contract(self):
        client = FakeCohereClient([FakeResult(0, 0.83)])

        result = CohereReranker(client=client).rerank("q", [chunk("a", "text")])

        assert 0.0 <= result[0].score <= 1.0
