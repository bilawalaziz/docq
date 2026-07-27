import pytest

from app.services.retrieval.base import ChunkResult
from app.services.retrieval.transform import (
    HydeRetriever,
    MultiQueryRetriever,
    parse_rewrites,
    reciprocal_rank_fusion,
)


def chunk(chunk_id, score=0.5):
    return ChunkResult(
        chunk_id=chunk_id, text=f"text {chunk_id}", score=score, document_id="d1"
    )


class FakeRetriever:
    def __init__(self, by_query=None, default=None):
        self.by_query = by_query or {}
        self.default = default if default is not None else [chunk("a"), chunk("b")]
        self.queries = []

    async def retrieve(self, query, top_k=5, filter_doc_ids=None):
        self.queries.append(query)
        return [c.model_copy() for c in self.by_query.get(query, self.default)][:top_k]


class FakeLLM:
    def __init__(self, response="generated text"):
        self.response = response
        self.prompts = []

    async def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return self.response, {}, {}


class BrokenLLM:
    async def generate(self, prompt, **kwargs):
        raise RuntimeError("model server down")


class TestReciprocalRankFusion:
    def test_rewards_chunks_ranked_well_across_rankings(self):
        fused = reciprocal_rank_fusion(
            [
                [chunk("a"), chunk("b"), chunk("c")],
                [chunk("b"), chunk("a"), chunk("d")],
            ]
        )

        # b is 2nd then 1st; a is 1st then 2nd -- a edges it on the earlier rank
        assert [c.chunk_id for c in fused][:2] == ["a", "b"]

    def test_deduplicates_across_rankings(self):
        fused = reciprocal_rank_fusion([[chunk("a")], [chunk("a")], [chunk("a")]])

        assert [c.chunk_id for c in fused] == ["a"]

    def test_a_chunk_in_every_ranking_beats_one_seen_once(self):
        fused = reciprocal_rank_fusion(
            [
                [chunk("shared"), chunk("only_here")],
                [chunk("shared")],
                [chunk("shared")],
            ]
        )

        assert fused[0].chunk_id == "shared"

    def test_scores_stay_within_the_chunk_result_contract(self):
        fused = reciprocal_rank_fusion([[chunk("a"), chunk("b")], [chunk("b")]])

        assert all(0.0 <= c.score <= 1.0 for c in fused)

    def test_empty_input(self):
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[], []]) == []


class TestParseRewrites:
    def test_strips_numbering_and_bullets(self):
        raw = "1. What is the first one?\n2) And the second one here\n- third variant here"

        assert parse_rewrites(raw, 3) == [
            "What is the first one?",
            "And the second one here",
            "third variant here",
        ]

    def test_drops_fragments_and_duplicates(self):
        raw = "ok\nWhat is the real question here?\nWhat is the real question here?"

        assert parse_rewrites(raw, 5) == ["What is the real question here?"]

    def test_respects_the_limit(self):
        raw = "\n".join(f"question number {i} here" for i in range(10))

        assert len(parse_rewrites(raw, 3)) == 3

    def test_empty_response(self):
        assert parse_rewrites("", 3) == []


@pytest.mark.anyio
class TestHydeRetriever:
    async def test_searches_with_the_generated_passage(self):
        inner = FakeRetriever()
        llm = FakeLLM("Mitochondria produce energy for the cell.")

        await HydeRetriever(inner, llm).retrieve("what makes energy?", top_k=2)

        assert "Mitochondria produce energy" in inner.queries[0]

    async def test_keeps_the_original_question_for_lexical_matching(self):
        # Hybrid search still has a keyword half; dropping the question entirely
        # would hand BM25 only hallucinated text.
        inner = FakeRetriever()

        await HydeRetriever(inner, FakeLLM("passage")).retrieve("what makes energy?")

        assert "what makes energy?" in inner.queries[0]

    async def test_can_search_with_the_passage_alone(self):
        inner = FakeRetriever()

        await HydeRetriever(inner, FakeLLM("passage"), include_query=False).retrieve("q")

        assert inner.queries[0] == "passage"

    async def test_falls_back_to_the_raw_query_when_the_llm_fails(self):
        inner = FakeRetriever()

        results = await HydeRetriever(inner, BrokenLLM()).retrieve("original question")

        assert inner.queries == ["original question"]
        assert results


@pytest.mark.anyio
class TestMultiQueryRetriever:
    async def test_retrieves_for_the_original_and_each_rewrite(self):
        inner = FakeRetriever()
        llm = FakeLLM("how do cells make power?\nwhat generates cellular energy?")

        await MultiQueryRetriever(inner, llm, n_queries=2).retrieve("what makes energy?")

        assert inner.queries[0] == "what makes energy?"
        assert len(inner.queries) == 3

    async def test_fuses_results_from_all_variants(self):
        inner = FakeRetriever(
            by_query={
                "q": [chunk("a")],
                "variant one here": [chunk("b")],
            },
            default=[chunk("c")],
        )
        llm = FakeLLM("variant one here")

        results = await MultiQueryRetriever(inner, llm, n_queries=1).retrieve("q", top_k=5)

        assert {c.chunk_id for c in results} == {"a", "b"}

    async def test_respects_top_k_after_fusion(self):
        inner = FakeRetriever(default=[chunk("a"), chunk("b"), chunk("c")])

        results = await MultiQueryRetriever(inner, FakeLLM("another question here")).retrieve(
            "q", top_k=2
        )

        assert len(results) == 2

    async def test_falls_back_to_the_raw_query_when_expansion_fails(self):
        inner = FakeRetriever()

        results = await MultiQueryRetriever(inner, BrokenLLM()).retrieve("original")

        assert inner.queries == ["original"]
        assert results
