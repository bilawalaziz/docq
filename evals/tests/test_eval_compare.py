import pytest

from evals.compare import check_configs_comparable, compare
from evals.configs import RetrievalConfig
from evals.schema import QueryOutcome, RunResult


def run(name, scores, fingerprint="fp1"):
    return RunResult(
        config_name=name,
        dataset_fingerprint=fingerprint,
        outcomes=[
            QueryOutcome(item_id=f"q{i}", question="?", metrics={"recall@5": s})
            for i, s in enumerate(scores)
        ],
    )


class TestCompare:
    def test_pairs_queries_by_id(self):
        result = compare(
            [run("base", [0.0, 1.0]), run("variant", [1.0, 1.0])],
            baseline_name="base",
        )

        stats = result.deltas["recall@5"]["variant"]
        assert (stats["wins"], stats["losses"], stats["ties"]) == (1, 0, 1)
        assert stats["mean_delta"] == pytest.approx(0.5)

    def test_first_run_is_the_default_baseline(self):
        assert compare([run("a", [1.0]), run("b", [1.0])]).baseline == "a"

    def test_ignores_queries_that_errored(self):
        base = run("base", [1.0, 1.0])
        variant = run("variant", [1.0, 1.0])
        variant.outcomes[1].error = "boom"

        assert compare([base, variant], "base").deltas["recall@5"]["variant"]["n"] == 1

    def test_warns_when_datasets_differ(self):
        result = compare(
            [run("base", [1.0]), run("variant", [1.0], fingerprint="other")], "base"
        )

        assert any("different datasets" in w for w in result.warnings)

    def test_warns_on_small_sample(self):
        assert any("indicative" in w for w in compare([run("base", [1.0])]).warnings)

    def test_empty_input_raises(self):
        with pytest.raises(ValueError):
            compare([])


class TestConfigComparability:
    def test_reranker_only_difference_is_comparable(self):
        # The valid comparison: same pool, different reordering.
        configs = [
            RetrievalConfig("a", reranker="noop"),
            RetrievalConfig("b", reranker="minilm"),
        ]
        assert check_configs_comparable(configs) == []

    def test_flags_different_retrievers(self):
        configs = [
            RetrievalConfig("a", retriever="hybrid"),
            RetrievalConfig("b", retriever="vector"),
        ]
        assert any("different retrievers" in p for p in check_configs_comparable(configs))

    def test_flags_different_candidate_pools(self):
        # Rerankers choosing from different pools are not being compared fairly.
        configs = [
            RetrievalConfig("a", candidate_multiplier=2),
            RetrievalConfig("b", candidate_multiplier=8),
        ]
        assert any("same pool" in p for p in check_configs_comparable(configs))

    def test_flags_different_top_k(self):
        configs = [RetrievalConfig("a", top_k=5), RetrievalConfig("b", top_k=10)]
        assert any("top_k" in p for p in check_configs_comparable(configs))
