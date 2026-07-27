"""Calibrating the confidence threshold.

The sweep's job is to make the trade visible: tokens saved against recall
given up. The tests that matter are the ones where a threshold looks good on
the headline number and is actually a regression.
"""

import pytest

from evals.cutoff import QueryObservation, recommend, render, sweep


def observation(pairs, chars=100, item_id="q1"):
    """pairs: list of (relevance, is_relevant)."""
    return QueryObservation(
        item_id=item_id,
        relevances=[r for r, _ in pairs],
        is_relevant=[flag for _, flag in pairs],
        chunk_chars=[chars] * len(pairs),
    )


class TestSweep:
    def test_a_zero_threshold_drops_nothing(self):
        rows = sweep([observation([(0.9, True), (0.001, False)])], (0.0,))

        assert rows[0].chunks_dropped == 0
        assert rows[0].recall_retained == 1.0

    def test_a_threshold_drops_what_falls_below_it(self):
        rows = sweep([observation([(0.9, True), (0.1, False)])], (0.5,))

        assert rows[0].chunks_dropped == 1
        assert rows[0].chunks_kept == 1

    def test_recall_is_measured_against_what_was_retrieved(self):
        # Two relevant chunks retrieved, one cut. The corpus may hold ten more;
        # the cutoff is not answerable for those.
        rows = sweep([observation([(0.9, True), (0.2, True)])], (0.5,))

        assert rows[0].relevant_retrieved == 2
        assert rows[0].relevant_kept == 1
        assert rows[0].recall_retained == pytest.approx(0.5)

    def test_recall_is_none_when_nothing_relevant_was_retrieved(self):
        # Not 1.0. There is no recall to retain, and reporting perfection would
        # be the most flattering possible reading of a broken run.
        rows = sweep([observation([(0.9, False)])], (0.5,))

        assert rows[0].recall_retained is None

    def test_unscored_chunks_are_kept_at_every_threshold(self):
        rows = sweep([observation([(None, True), (None, False)])], (0.9,))

        assert rows[0].chunks_dropped == 0

    def test_each_threshold_gets_its_own_row(self):
        rows = sweep([observation([(0.5, True)])], (0.0, 0.4, 0.6))

        assert [row.threshold for row in rows] == [0.0, 0.4, 0.6]
        assert [row.chunks_kept for row in rows] == [1, 1, 0]


class TestAbstention:
    def test_an_empty_survivor_set_is_an_abstention(self):
        rows = sweep([observation([(0.1, False), (0.05, False)])], (0.5,))

        assert rows[0].queries_abstained == 1

    def test_abstaining_on_an_answerable_query_is_counted_separately(self):
        # The number that decides whether a threshold is usable. Abstaining
        # where retrieval found the answer is a regression, not a saving.
        rows = sweep([observation([(0.1, True)])], (0.5,))

        assert rows[0].queries_abstained == 1
        assert rows[0].false_abstentions == 1

    def test_abstaining_where_nothing_was_relevant_is_not_false(self):
        rows = sweep([observation([(0.1, False)])], (0.5,))

        assert rows[0].queries_abstained == 1
        assert rows[0].false_abstentions == 0

    def test_a_query_with_no_chunks_is_not_an_abstention(self):
        rows = sweep([QueryObservation(item_id="q", relevances=[])], (0.5,))

        assert rows[0].queries_abstained == 0


class TestTokenSavings:
    def test_dropped_chunks_count_towards_the_saving(self):
        rows = sweep([observation([(0.9, True), (0.1, False)], chars=400)], (0.5,))

        assert rows[0].tokens_saved == 100

    def test_an_abstention_saves_the_whole_context(self):
        # No generation happens at all, so every chunk's tokens are avoided.
        rows = sweep([observation([(0.1, False), (0.05, False)], chars=400)], (0.5,))

        # 2 dropped chunks plus the skipped prompt: 800 + 800 chars.
        assert rows[0].tokens_saved == 400


class TestRecommendation:
    def test_picks_the_highest_safe_threshold(self):
        rows = sweep([observation([(0.9, True), (0.3, False), (0.05, False)])],
                     (0.0, 0.1, 0.4, 0.95))

        best = recommend(rows, min_recall=1.0)

        assert best.threshold == 0.4

    def test_refuses_when_every_threshold_costs_recall(self):
        # A real answer: on this corpus an absolute cutoff is not usable.
        rows = sweep([observation([(0.2, True)])], (0.5, 0.9))

        assert recommend(rows, min_recall=1.0) is None

    def test_never_recommends_a_false_abstention(self):
        rows = sweep(
            [
                observation([(0.9, True)], item_id="a"),
                observation([(0.1, True)], item_id="b"),
            ],
            (0.0, 0.5),
        )

        best = recommend(rows, min_recall=0.4)

        # 0.5 keeps recall at 0.5 but abstains on a query that had the answer.
        assert best.threshold == 0.0


class TestRender:
    def test_marks_the_recommendation(self):
        rows = sweep([observation([(0.9, True), (0.1, False)])], (0.0, 0.5))
        best = recommend(rows, min_recall=1.0)

        output = render(rows, best)

        assert "<-" in output
        assert "confidence_min_relevance = 0.5" in output

    def test_says_so_when_there_is_no_safe_threshold(self):
        rows = sweep([observation([(0.2, True)])], (0.5,))

        output = render(rows, recommend(rows, min_recall=1.0))

        assert "Leave confidence_min_relevance at 0.0" in output

    def test_renders_an_undefined_recall_without_crashing(self):
        rows = sweep([observation([(0.9, False)])], (0.0,))

        assert "n/a" in render(rows, None)
