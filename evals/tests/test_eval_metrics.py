import math

import pytest

from evals.metrics import (
    average_precision_at_k,
    dcg_at_k,
    dedupe_preserving_order,
    evaluate_query,
    hit_rate_at_k,
    mean_metrics,
    ndcg_at_k,
    paired_delta,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    truncate,
)

RANKING = ["a", "b", "c", "d", "e"]
RELEVANT = {"b", "e"}


class TestPrecision:
    def test_counts_hits_in_top_k(self):
        assert precision_at_k(RANKING, RELEVANT, 5) == pytest.approx(2 / 5)
        assert precision_at_k(RANKING, RELEVANT, 2) == pytest.approx(1 / 2)

    def test_no_hits_is_zero(self):
        assert precision_at_k(RANKING, {"zzz"}, 5) == 0.0

    def test_denominator_stays_k_when_underretrieved(self):
        # Two results, k=5, one relevant -> 1/5, not 1/2. Under-retrieval should
        # not look like high precision.
        assert precision_at_k(["a", "b"], {"b"}, 5) == pytest.approx(1 / 5)

    def test_empty_relevant_is_zero_not_nan(self):
        assert precision_at_k(RANKING, set(), 5) == 0.0

    def test_empty_ranking_is_zero(self):
        assert precision_at_k([], RELEVANT, 5) == 0.0


class TestRecall:
    def test_fraction_of_relevant_found(self):
        assert recall_at_k(RANKING, RELEVANT, 5) == pytest.approx(1.0)
        assert recall_at_k(RANKING, RELEVANT, 2) == pytest.approx(0.5)

    def test_empty_relevant_is_undefined(self):
        assert math.isnan(recall_at_k(RANKING, set(), 5))

    def test_empty_ranking_is_zero(self):
        assert recall_at_k([], RELEVANT, 5) == 0.0

    def test_all_items_relevant(self):
        assert recall_at_k(RANKING, set(RANKING), 5) == pytest.approx(1.0)


class TestHitRateAndMRR:
    def test_hit_rate_is_binary(self):
        assert hit_rate_at_k(RANKING, RELEVANT, 2) == 1.0
        assert hit_rate_at_k(RANKING, RELEVANT, 1) == 0.0

    def test_reciprocal_rank_uses_first_hit(self):
        # first relevant item "b" sits at rank 2
        assert reciprocal_rank(RANKING, RELEVANT) == pytest.approx(0.5)
        assert reciprocal_rank(RANKING, {"a"}) == pytest.approx(1.0)

    def test_reciprocal_rank_zero_when_absent(self):
        assert reciprocal_rank(RANKING, {"zzz"}) == 0.0

    def test_reciprocal_rank_respects_cutoff(self):
        assert reciprocal_rank(RANKING, {"e"}, k=3) == 0.0
        assert reciprocal_rank(RANKING, {"e"}, k=5) == pytest.approx(1 / 5)

    def test_empty_relevant_is_undefined(self):
        assert math.isnan(reciprocal_rank(RANKING, set()))
        assert math.isnan(hit_rate_at_k(RANKING, set(), 5))


class TestDCGAndNDCG:
    def test_dcg_matches_hand_computed_value(self):
        # gains 1.0 at ranks 1 and 3:
        #   1/log2(2) + 1/log2(4) = 1.0 + 0.5 = 1.5
        grades = {"a": 1.0, "c": 1.0}
        assert dcg_at_k(RANKING, grades, 5) == pytest.approx(1.5)

    def test_ndcg_matches_hand_computed_value(self):
        # relevant at ranks 2 and 5:
        #   DCG   = 1/log2(3) + 1/log2(6) = 0.63093 + 0.38685 = 1.01778
        #   ideal = 1/log2(2) + 1/log2(3) = 1.0     + 0.63093 = 1.63093
        #   nDCG  = 0.62405
        assert ndcg_at_k(RANKING, RELEVANT, 5) == pytest.approx(0.62405, abs=1e-5)

    def test_perfect_ranking_is_one(self):
        assert ndcg_at_k(["b", "e", "a"], RELEVANT, 5) == pytest.approx(1.0)

    def test_graded_relevance_rewards_ordering(self):
        grades = {"b": 3.0, "e": 1.0}
        good = ndcg_at_k(["b", "e"], RELEVANT, 5, grades)
        bad = ndcg_at_k(["e", "b"], RELEVANT, 5, grades)
        assert good == pytest.approx(1.0)
        assert bad < good

    def test_empty_relevant_is_undefined(self):
        assert math.isnan(ndcg_at_k(RANKING, set(), 5))

    def test_no_hits_is_zero(self):
        assert ndcg_at_k(RANKING, {"zzz"}, 5) == 0.0


class TestAveragePrecision:
    def test_matches_hand_computed_value(self):
        # hits at ranks 2 and 5 -> (1/2 + 2/5) / 2 = 0.45
        assert average_precision_at_k(RANKING, RELEVANT, 5) == pytest.approx(0.45)

    def test_normalizes_by_reachable_hits(self):
        # 3 relevant but only 1 slot: a perfect single hit should score 1.0
        assert average_precision_at_k(["a"], {"a", "b", "c"}, 1) == pytest.approx(1.0)


class TestGuardsAndHelpers:
    @pytest.mark.parametrize("k", [0, -1])
    @pytest.mark.parametrize(
        "fn", [precision_at_k, recall_at_k, hit_rate_at_k, average_precision_at_k]
    )
    def test_non_positive_k_raises(self, fn, k):
        # Failing loudly beats silently returning 0.0 and hiding a config bug.
        with pytest.raises(ValueError):
            fn(RANKING, RELEVANT, k)

    def test_truncate_rejects_non_positive_k(self):
        with pytest.raises(ValueError):
            truncate(RANKING, 0)

    def test_dedupe_keeps_first_occurrence(self):
        assert dedupe_preserving_order(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]

    def test_relevant_accepts_list_with_duplicates(self):
        assert recall_at_k(RANKING, ["b", "b", "e"], 5) == pytest.approx(1.0)


class TestEvaluateQuery:
    def test_returns_expected_keys(self):
        scores = evaluate_query(RANKING, RELEVANT, ks=(1, 5))

        assert set(scores) == {
            "mrr", "n_retrieved", "n_relevant",
            "precision@1", "recall@1", "hit_rate@1", "ndcg@1", "ap@1",
            "precision@5", "recall@5", "hit_rate@5", "ndcg@5", "ap@5",
        }

    def test_dedupes_before_scoring(self):
        # Duplicate ids must not let one relevant chunk count twice.
        scores = evaluate_query(["b", "b", "b"], RELEVANT, ks=(3,))
        assert scores["recall@3"] == pytest.approx(0.5)
        assert scores["n_retrieved"] == 1.0


class TestMeanMetrics:
    def test_skips_nan(self):
        rows = [{"recall@5": 1.0}, {"recall@5": math.nan}, {"recall@5": 0.0}]
        assert mean_metrics(rows)["recall@5"] == pytest.approx(0.5)

    def test_all_nan_stays_nan(self):
        assert math.isnan(mean_metrics([{"x": math.nan}])["x"])

    def test_empty_input(self):
        assert mean_metrics([]) == {}


class TestPairedDelta:
    def test_counts_wins_losses_ties(self):
        stats = paired_delta([0.0, 1.0, 0.5], [1.0, 0.0, 0.5])

        assert (stats.wins, stats.losses, stats.ties, stats.n) == (1, 1, 1, 3)
        assert stats.mean_delta == pytest.approx(0.0)

    def test_consistent_improvement_has_positive_ci(self):
        stats = paired_delta([0.1] * 20, [0.5] * 20)

        assert stats.mean_delta == pytest.approx(0.4)
        assert stats.ci_low > 0

    def test_drops_nan_pairs(self):
        stats = paired_delta([math.nan, 0.0], [1.0, 1.0])
        assert stats.n == 1

    def test_all_nan_returns_empty_stats(self):
        stats = paired_delta([math.nan], [math.nan])
        assert stats.n == 0
        assert math.isnan(stats.mean_delta)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            paired_delta([1.0], [1.0, 2.0])

    def test_is_deterministic(self):
        args = ([0.0, 0.2, 0.4, 0.1], [0.3, 0.5, 0.2, 0.6])
        assert paired_delta(*args) == paired_delta(*args)
