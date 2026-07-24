import httpx
import pytest

from app.services.retrieval.base import ChunkResult
from evals.colbert_reranker import ColbertReranker, ColbertRerankerError


def chunk(chunk_id, text, score=0.5):
    return ChunkResult(chunk_id=chunk_id, text=text, score=score, document_id="d1")


def fake_post(payload, status_code=200):
    def _post(url, json, timeout):
        request = httpx.Request("POST", url)
        return httpx.Response(status_code, json=payload, request=request)

    return _post


class TestColbertReranker:
    def test_reorders_by_maxsim_score(self, monkeypatch):
        monkeypatch.setattr(
            "evals.colbert_reranker.httpx.post",
            fake_post({"results": [
                {"index": 2, "score": 24.0},
                {"index": 0, "score": 18.0},
                {"index": 1, "score": 12.0},
            ]}),
        )
        chunks = [chunk("a", "one"), chunk("b", "two"), chunk("c", "three")]

        result = ColbertReranker(url="http://x").rerank("q", chunks)

        assert [c.chunk_id for c in result] == ["c", "a", "b"]

    def test_normalizes_unbounded_scores_into_the_contract(self, monkeypatch):
        # MaxSim scores are not bounded, but ChunkResult requires 0..1.
        monkeypatch.setattr(
            "evals.colbert_reranker.httpx.post",
            fake_post({"results": [
                {"index": 0, "score": 31.5},
                {"index": 1, "score": 4.2},
            ]}),
        )
        chunks = [chunk("a", "one"), chunk("b", "two")]

        result = ColbertReranker(url="http://x").rerank("q", chunks)

        assert [c.score for c in result] == [1.0, 0.0]
        assert all(0.0 <= c.score <= 1.0 for c in result)

    def test_identical_scores_map_to_midpoint(self, monkeypatch):
        monkeypatch.setattr(
            "evals.colbert_reranker.httpx.post",
            fake_post({"results": [
                {"index": 0, "score": 7.0},
                {"index": 1, "score": 7.0},
            ]}),
        )

        result = ColbertReranker(url="http://x").rerank(
            "q", [chunk("a", "one"), chunk("b", "two")]
        )

        assert [c.score for c in result] == [0.5, 0.5]

    def test_empty_input_makes_no_request(self, monkeypatch):
        def explode(*args, **kwargs):
            raise AssertionError("should not call the sidecar")

        monkeypatch.setattr("evals.colbert_reranker.httpx.post", explode)

        assert ColbertReranker(url="http://x").rerank("q", []) == []

    def test_unreachable_sidecar_gives_actionable_error(self, monkeypatch):
        def refuse(url, json, timeout):
            raise httpx.ConnectError("connection refused")

        monkeypatch.setattr("evals.colbert_reranker.httpx.post", refuse)

        with pytest.raises(ColbertRerankerError, match="docker compose up"):
            ColbertReranker(url="http://x").rerank("q", [chunk("a", "t")])

    def test_server_error_is_wrapped(self, monkeypatch):
        monkeypatch.setattr(
            "evals.colbert_reranker.httpx.post", fake_post({"detail": "boom"}, 500)
        )

        with pytest.raises(ColbertRerankerError):
            ColbertReranker(url="http://x").rerank("q", [chunk("a", "t")])
