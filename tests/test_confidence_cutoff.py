"""The stage that decides what the model is allowed to be paid to read.

The cases that matter here are the ones where dropping is wrong: an unknown
score, a uniformly weak result set, and a caller that never configured a
threshold at all.
"""

import pytest

from app.services.qa.confidence import ConfidenceFilter
from app.services.retrieval.base import ChunkResult


def chunk(relevance, score=0.5, chunk_id="c"):
    return ChunkResult(
        chunk_id=chunk_id,
        text="text",
        score=score,
        document_id="d1",
        relevance=relevance,
    )


class TestAbsoluteFloor:
    def test_drops_chunks_below_the_floor(self):
        result = ConfidenceFilter(min_relevance=0.5).apply(
            [chunk(0.9), chunk(0.2), chunk(0.6)]
        )

        assert [c.relevance for c in result.kept] == [0.9, 0.6]
        assert result.dropped_below_floor == 1

    def test_abstains_when_nothing_clears_it(self):
        result = ConfidenceFilter(min_relevance=0.5).apply([chunk(0.1), chunk(0.2)])

        assert result.kept == []
        assert result.abstained is True

    def test_the_boundary_is_inclusive(self):
        result = ConfidenceFilter(min_relevance=0.5).apply([chunk(0.5)])

        assert len(result.kept) == 1


class TestRelativeFloor:
    def test_drops_chunks_far_below_the_best(self):
        result = ConfidenceFilter(relative_floor=0.5).apply(
            [chunk(0.8), chunk(0.5), chunk(0.1)]
        )

        assert [c.relevance for c in result.kept] == [0.8, 0.5]
        assert result.dropped_below_relative == 1

    def test_keeps_everything_when_the_set_is_uniform(self):
        # A query the corpus cannot answer scores every chunk equally badly.
        # The relative floor has nothing to say about that; only the absolute
        # floor can, which is the whole reason both exist.
        result = ConfidenceFilter(relative_floor=0.5).apply(
            [chunk(0.01), chunk(0.01), chunk(0.01)]
        )

        assert len(result.kept) == 3

    def test_can_never_abstain_on_its_own(self):
        result = ConfidenceFilter(relative_floor=0.99).apply([chunk(0.4), chunk(0.001)])

        # The top chunk always clears a bar defined as a fraction of itself.
        assert result.abstained is False
        assert len(result.kept) == 1


class TestUnknownRelevance:
    def test_a_chunk_with_no_relevance_is_kept(self):
        # None means the retriever could not say, not that it said zero.
        # Deleting it would let a filter silently empty a working retriever.
        result = ConfidenceFilter(min_relevance=0.9).apply([chunk(None)])

        assert len(result.kept) == 1
        assert result.unscored == 1
        assert result.abstained is False

    def test_a_chunk_missing_the_attribute_entirely_is_kept(self):
        class Legacy:
            score = 0.5

        result = ConfidenceFilter(min_relevance=0.9).apply([Legacy()])

        assert len(result.kept) == 1
        assert result.unscored == 1

    def test_unknown_chunks_do_not_set_the_relative_bar(self):
        result = ConfidenceFilter(relative_floor=0.5).apply([chunk(None), chunk(0.8)])

        assert result.top_relevance == 0.8
        assert len(result.kept) == 2


class TestReporting:
    def test_reports_without_dropping_when_unconfigured(self):
        result = ConfidenceFilter().apply([chunk(0.9), chunk(0.001)])

        assert len(result.kept) == 2
        assert result.enabled is False
        assert result.considered == 2

    def test_top_relevance_is_the_absolute_figure(self):
        result = ConfidenceFilter().apply([chunk(0.42, score=1.0)])

        # score would say 1.0 here; relevance is what gets reported.
        assert result.top_relevance == 0.42

    def test_an_empty_result_set_is_not_an_abstention(self):
        # Nothing was retrieved, so the cutoff made no decision. Calling that
        # an abstention would blame the filter for an empty corpus.
        result = ConfidenceFilter(min_relevance=0.5).apply([])

        assert result.abstained is False
        assert result.considered == 0

    def test_as_dict_counts_both_drop_reasons_separately(self):
        result = ConfidenceFilter(min_relevance=0.2, relative_floor=0.5).apply(
            [chunk(0.8), chunk(0.3), chunk(0.1)]
        )
        payload = result.as_dict()

        assert payload["dropped_below_floor"] == 1
        assert payload["dropped_below_relative"] == 1
        assert payload["dropped"] == 2
        assert payload["kept"] == 1


class TestMaxChunks:
    def test_caps_the_survivors(self):
        result = ConfidenceFilter(max_chunks=2).apply(
            [chunk(0.9), chunk(0.8), chunk(0.7)]
        )

        assert len(result.kept) == 2

    @pytest.mark.parametrize("cap", [0, -1])
    def test_a_non_positive_cap_is_no_cap(self, cap):
        result = ConfidenceFilter(max_chunks=cap).apply([chunk(0.9), chunk(0.8)])

        assert len(result.kept) == 2
