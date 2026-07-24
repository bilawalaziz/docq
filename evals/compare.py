"""Paired comparison between retrieval configurations.

Averages alone will always differ a little. What matters is whether a
difference is consistent across queries, so every metric is compared per query
and reported as wins/losses/ties with a bootstrap interval.
"""

from app.core.logging import get_logger
from evals.metrics import paired_delta
from evals.runner import MIN_ITEMS_FOR_COMPARISON
from evals.schema import ComparisonResult, RunResult

logger = get_logger(__name__)

HEADLINE_METRICS = ("recall@5", "ndcg@5", "mrr", "precision@5", "hit_rate@5")


def _aligned(baseline: RunResult, variant: RunResult, metric: str):
    """Metric values for queries both runs completed, in the same order."""
    variant_by_id = {o.item_id: o for o in variant.outcomes}
    pairs = [
        (o.metrics[metric], variant_by_id[o.item_id].metrics[metric])
        for o in baseline.outcomes
        if o.error is None
        and o.item_id in variant_by_id
        and variant_by_id[o.item_id].error is None
        and metric in o.metrics
        and metric in variant_by_id[o.item_id].metrics
    ]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def compare(
    runs: list[RunResult],
    baseline_name: str | None = None,
    metrics: tuple[str, ...] = HEADLINE_METRICS,
) -> ComparisonResult:
    if not runs:
        raise ValueError("nothing to compare")

    baseline = next(
        (r for r in runs if r.config_name == baseline_name), runs[0]
    )
    warnings: list[str] = []

    fingerprints = {r.dataset_fingerprint for r in runs}
    if len(fingerprints) > 1:
        warnings.append(
            "Runs were scored against different datasets; the comparison is not valid."
        )

    n_scored = baseline.n_scored
    if n_scored < MIN_ITEMS_FOR_COMPARISON:
        warnings.append(
            f"Only {n_scored} scored queries. Treat differences as indicative, not "
            "conclusive: a confidence interval spanning zero means the two "
            "configurations are indistinguishable at this sample size."
        )

    deltas: dict[str, dict[str, dict[str, float]]] = {}
    for metric in metrics:
        deltas[metric] = {}
        for run in runs:
            if run.config_name == baseline.config_name:
                continue
            base_values, variant_values = _aligned(baseline, run, metric)
            if not base_values:
                continue
            stats = paired_delta(base_values, variant_values)
            deltas[metric][run.config_name] = {
                "mean_delta": stats.mean_delta,
                "wins": float(stats.wins),
                "losses": float(stats.losses),
                "ties": float(stats.ties),
                "n": float(stats.n),
                "ci_low": stats.ci_low,
                "ci_high": stats.ci_high,
            }

    return ComparisonResult(
        baseline=baseline.config_name,
        dataset_fingerprint=baseline.dataset_fingerprint,
        runs=runs,
        deltas=deltas,
        warnings=warnings,
    )


def check_configs_comparable(configs) -> list[str]:
    """Flag comparisons where more than the reranker differs.

    Reranking reorders a fixed candidate pool, so recall@k *can* legitimately
    improve: a relevant chunk sitting at rank 7 moves into the top 5. What
    would invalidate the comparison is the pools themselves differing, which is
    a property of the configuration rather than something inferable from the
    metrics.
    """
    problems = []
    if len({c.retriever for c in configs}) > 1:
        problems.append(
            "Configurations use different retrievers, so differences reflect "
            "retrieval as well as reranking."
        )
    if len({c.candidate_multiplier for c in configs}) > 1:
        problems.append(
            "Configurations fetch different numbers of candidates, so the rerankers "
            "are not choosing from the same pool."
        )
    if len({c.top_k for c in configs}) > 1:
        problems.append("Configurations use different top_k values.")
    return problems
