"""The cross-encoder's two outputs.

`score` orders chunks within one response. `relevance` says whether they are
any good. Before this split there was only `score`, and because it is min-max
normalised the best chunk was reported at 1.0 whether the model rated it +2 or
-11 — which is to say, a query the corpus could not answer came back looking
like the most confident result in the system.

The logits used here are real. Measured against
cross-encoder/ms-marco-MiniLM-L-6-v2 with "What is the parental leave policy?":
a passage stating the policy scores +2.086, a tangentially related one -4.437,
and unrelated passages cluster at -11.3.
"""

import pytest

from app.services.retrieval.base import ChunkResult

reranker_module = pytest.importorskip("app.services.reranker")
Reranker = reranker_module.Reranker
_sigmoid = reranker_module._sigmoid


class StubModel:
    """Stands in for the CrossEncoder so the assertions are about calibration
    rather than about what a 22M-parameter model thinks of a sentence."""

    def __init__(self, scores, activation=None):
        self.scores = scores
        self.activation_fn = activation

    def predict(self, pairs):
        return self.scores[: len(pairs)]


def build(scores, activation=None):
    reranker = Reranker.__new__(Reranker)
    reranker.model = StubModel(scores, activation)
    activation_name = type(activation).__name__.lower()
    reranker.returns_probabilities = activation_name == "sigmoid"
    return reranker


def chunks(n):
    return [
        ChunkResult(chunk_id=f"c{i}", text=f"text {i}", score=0.0, document_id="d1")
        for i in range(n)
    ]


class TestSigmoid:
    def test_maps_the_measured_relevant_logit_high(self):
        assert _sigmoid(2.086) == pytest.approx(0.8896, abs=1e-4)

    def test_maps_the_measured_irrelevant_logit_to_almost_zero(self):
        assert _sigmoid(-11.3) < 0.0001

    def test_survives_a_large_negative_logit(self):
        # The naive form overflows on exp(-x) for very negative x.
        assert _sigmoid(-800.0) == 0.0

    def test_survives_a_large_positive_logit(self):
        assert _sigmoid(800.0) == 1.0


class TestRelevance:
    def test_a_relevant_passage_scores_high(self):
        reranker = build([2.086])

        result = reranker.rerank("q", chunks(1))

        assert result[0].relevance > 0.8

    def test_an_irrelevant_passage_scores_near_zero(self):
        reranker = build([-11.3])

        result = reranker.rerank("q", chunks(1))

        assert result[0].relevance < 0.001

    def test_relevance_is_comparable_across_queries(self):
        # The same passage rated the same way must report the same relevance
        # regardless of what it was ranked against. This is exactly what score
        # cannot do.
        alone = build([2.086]).rerank("q", chunks(1))[0].relevance
        alongside = build([2.086, -11.3]).rerank("q", chunks(2))[0].relevance

        assert alone == pytest.approx(alongside)

    def test_a_hopeless_result_set_still_scores_low(self):
        # The regression this whole split exists for: every candidate is
        # irrelevant, and min-max still promotes one of them to score 1.0.
        reranker = build([-11.384, -11.396, -11.331])

        result = reranker.rerank("q", chunks(3))

        assert result[0].score == 1.0
        assert result[0].relevance < 0.001

    def test_a_model_that_already_outputs_probabilities_is_not_squashed(self):
        class Sigmoid:
            pass

        reranker = build([0.92, 0.03], activation=Sigmoid())

        result = reranker.rerank("q", chunks(2))

        # Applying sigmoid again would drag 0.92 down towards 0.71.
        assert result[0].relevance == pytest.approx(0.92)


class TestOrdering:
    def test_still_sorts_best_first(self):
        reranker = build([-5.0, 3.0])

        result = reranker.rerank("q", chunks(2))

        assert result[0].chunk_id == "c1"

    def test_score_stays_min_max_normalised(self):
        reranker = build([-5.0, 0.0, 3.0])

        result = reranker.rerank("q", chunks(3))

        assert [c.score for c in result] == [1.0, pytest.approx(0.625), 0.0]

    def test_an_empty_list_is_returned_untouched(self):
        assert build([]).rerank("q", []) == []

    def test_identical_scores_map_to_the_midpoint(self):
        reranker = build([1.0, 1.0])

        result = reranker.rerank("q", chunks(2))

        assert [c.score for c in result] == [0.5, 0.5]
        # ...but relevance still reports what the model actually said.
        assert result[0].relevance == pytest.approx(_sigmoid(1.0))
