"""Per-request stats: retrieval spread, cost basis, and the guard wiring."""

import pytest

from app.services.llm.pricing import estimate_cost
from app.services.qa.stats import Stopwatch, summarize_retrieval


class FakeChunk:
    def __init__(self, score, document_id="doc1", chunk_id="c1", text="text"):
        self.score = score
        self.document_id = document_id
        self.chunk_id = chunk_id
        self.text = text


class TestSummarizeRetrieval:
    def test_summarizes_scores(self):
        summary = summarize_retrieval(
            [FakeChunk(0.9), FakeChunk(0.5), FakeChunk(0.1)], retriever="HybridRetriever"
        )

        assert summary["top_score"] == pytest.approx(0.9)
        assert summary["mean_score"] == pytest.approx(0.5)
        assert summary["min_score"] == pytest.approx(0.1)
        assert summary["score_spread"] == pytest.approx(0.8)

    def test_counts_distinct_documents(self):
        summary = summarize_retrieval(
            [FakeChunk(0.9, "a"), FakeChunk(0.8, "a"), FakeChunk(0.7, "b")]
        )

        assert summary["chunks"] == 3
        assert summary["documents"] == 2

    def test_no_chunks_leaves_scores_none(self):
        # Not zero: "nothing retrieved" and "retrieved something irrelevant"
        # are different outcomes and must not render identically.
        summary = summarize_retrieval([])

        assert summary["chunks"] == 0
        assert summary["top_score"] is None
        assert summary["score_spread"] is None

    def test_reranker_defaults_to_none_string(self):
        assert summarize_retrieval([], reranker="")["reranker"] == "none"


class TestEstimateCost:
    def test_local_provider_is_zero_not_unknown(self):
        # A self-hosted model genuinely has no per-token price.
        cost = estimate_cost("ollama", 1000, 500)

        assert cost.usd == 0.0
        assert cost.basis == "local"

    def test_hosted_without_a_rate_is_unknown_not_zero(self):
        # The distinction that matters: showing a billed request as free is
        # worse than showing nothing.
        cost = estimate_cost("openai", 1000, 500)

        assert cost.usd is None
        assert cost.basis == "unknown"

    def test_hosted_with_a_rate_is_arithmetic(self):
        # 1M input at $2 and 1M output at $6 -> $8 exactly.
        cost = estimate_cost("openai", 1_000_000, 1_000_000, 2.0, 6.0)

        assert cost.usd == pytest.approx(8.0)
        assert cost.basis == "priced"

    def test_rates_are_per_million_tokens(self):
        cost = estimate_cost("openai", 1000, 0, 2.0, 0.0)

        assert cost.usd == pytest.approx(0.002)

    def test_output_only_rate_still_prices(self):
        cost = estimate_cost("bedrock", 1000, 1000, 0.0, 6.0)

        assert cost.basis == "priced"
        assert cost.usd == pytest.approx(0.006)

    def test_provider_matching_is_case_insensitive(self):
        assert estimate_cost("OpenAI", 10, 10).basis == "unknown"


class TestStopwatch:
    def test_records_stages_in_milliseconds(self):
        watch = Stopwatch()
        watch.record("retrieval", 100.0, 100.25)

        assert watch.as_dict(300.0)["retrieval"] == pytest.approx(250.0)

    def test_total_is_always_present(self):
        assert Stopwatch().as_dict(12.5) == {"total": 12.5}
