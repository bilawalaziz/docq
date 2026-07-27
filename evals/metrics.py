"""Information-retrieval metrics.

Pure functions over ranked id lists. Deliberately stdlib-only and free of any
app, database or pydantic import so the whole module stays fast and importable
from CI without pulling model weights.

Conventions:
  - A ranking is a best-first sequence of ids, already deduplicated.
  - An undefined metric returns NaN (not 0.0), and `mean_metrics` skips NaN.
    Reporting 0.0 for "no ground truth" would silently drag averages down.
"""

import math
import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

Ranking = Sequence[str]
Relevant = Sequence[str] | set[str] | frozenset[str]
Grades = Mapping[str, float]


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")


def dedupe_preserving_order(ranking: Ranking) -> list[str]:
    seen = set()
    out = []
    for item in ranking:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def truncate(ranking: Ranking, k: int) -> list[str]:
    _check_k(k)
    return list(ranking[:k])


def precision_at_k(ranking: Ranking, relevant: Relevant, k: int) -> float:
    """Fraction of the top k that is relevant.

    The denominator stays k even when fewer than k results came back, so
    under-retrieval shows up as lower precision instead of being hidden.
    """
    _check_k(k)
    relevant = set(relevant)
    hits = sum(1 for item in ranking[:k] if item in relevant)
    return hits / k


def recall_at_k(ranking: Ranking, relevant: Relevant, k: int) -> float:
    _check_k(k)
    relevant = set(relevant)
    if not relevant:
        return math.nan
    hits = sum(1 for item in ranking[:k] if item in relevant)
    return hits / len(relevant)


def hit_rate_at_k(ranking: Ranking, relevant: Relevant, k: int) -> float:
    _check_k(k)
    relevant = set(relevant)
    if not relevant:
        return math.nan
    return 1.0 if any(item in relevant for item in ranking[:k]) else 0.0


def reciprocal_rank(ranking: Ranking, relevant: Relevant, k: int | None = None) -> float:
    """1/rank of the first relevant hit, else 0."""
    if k is not None:
        _check_k(k)
    relevant = set(relevant)
    if not relevant:
        return math.nan
    considered = ranking[:k] if k is not None else ranking
    for index, item in enumerate(considered, start=1):
        if item in relevant:
            return 1.0 / index
    return 0.0


def average_precision_at_k(ranking: Ranking, relevant: Relevant, k: int) -> float:
    _check_k(k)
    relevant = set(relevant)
    if not relevant:
        return math.nan
    hits = 0
    precision_sum = 0.0
    for index, item in enumerate(ranking[:k], start=1):
        if item in relevant:
            hits += 1
            precision_sum += hits / index
    # Normalize by the best achievable number of hits, so a query with more
    # relevant chunks than slots is not automatically penalised.
    denominator = min(len(relevant), k)
    return precision_sum / denominator


def dcg_at_k(ranking: Ranking, grades: Grades, k: int) -> float:
    _check_k(k)
    return sum(
        grades.get(item, 0.0) / math.log2(index + 1)
        for index, item in enumerate(ranking[:k], start=1)
    )


def ndcg_at_k(
    ranking: Ranking, relevant: Relevant, k: int, grades: Grades | None = None
) -> float:
    """DCG normalized by the ideal ordering.

    Without explicit grades every relevant id has gain 1.0 (binary relevance).
    """
    _check_k(k)
    relevant = set(relevant)
    if not relevant:
        return math.nan
    if grades is None:
        grades = {item: 1.0 for item in relevant}

    actual = dcg_at_k(ranking, grades, k)
    ideal_order = sorted(
        (grades.get(item, 0.0) for item in relevant), reverse=True
    )
    ideal = sum(
        gain / math.log2(index + 1)
        for index, gain in enumerate(ideal_order[:k], start=1)
    )
    if ideal == 0:
        return math.nan
    return actual / ideal


def evaluate_query(
    ranking: Ranking,
    relevant: Relevant,
    ks: Sequence[int] = (1, 3, 5, 10),
    grades: Grades | None = None,
) -> dict[str, float]:
    """All metrics for a single query, keyed like 'recall@5'."""
    ranking = dedupe_preserving_order(ranking)
    relevant = set(relevant)

    scores: dict[str, float] = {
        "mrr": reciprocal_rank(ranking, relevant),
        "n_retrieved": float(len(ranking)),
        "n_relevant": float(len(relevant)),
    }
    for k in ks:
        scores[f"precision@{k}"] = precision_at_k(ranking, relevant, k)
        scores[f"recall@{k}"] = recall_at_k(ranking, relevant, k)
        scores[f"hit_rate@{k}"] = hit_rate_at_k(ranking, relevant, k)
        scores[f"ndcg@{k}"] = ndcg_at_k(ranking, relevant, k, grades)
        scores[f"ap@{k}"] = average_precision_at_k(ranking, relevant, k)
    return scores


def mean_metrics(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Macro-average across queries, skipping NaN (undefined) values."""
    if not rows:
        return {}
    keys = {key for row in rows for key in row}
    means: dict[str, float] = {}
    for key in sorted(keys):
        values = [
            row[key] for row in rows if key in row and not math.isnan(row[key])
        ]
        means[key] = sum(values) / len(values) if values else math.nan
    return means


class DeltaStats(NamedTuple):
    mean_delta: float
    wins: int
    losses: int
    ties: int
    n: int
    ci_low: float
    ci_high: float


def paired_delta(
    baseline: Sequence[float],
    variant: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 0,
) -> DeltaStats:
    """Paired comparison of two configurations over the same queries.

    Pairs where either side is NaN are dropped. The confidence interval is a
    bootstrap over per-query deltas: with the small golden sets this pipeline
    runs on, a bare mean difference is not evidence on its own.
    """
    if len(baseline) != len(variant):
        raise ValueError(
            f"paired inputs must be equal length, got {len(baseline)} and {len(variant)}"
        )

    deltas = [
        v - b
        for b, v in zip(baseline, variant)
        if not (math.isnan(b) or math.isnan(v))
    ]
    n = len(deltas)
    if n == 0:
        return DeltaStats(math.nan, 0, 0, 0, 0, math.nan, math.nan)

    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)
    ties = n - wins - losses
    mean_delta = sum(deltas) / n

    rng = random.Random(seed)
    resampled_means = sorted(
        sum(rng.choices(deltas, k=n)) / n for _ in range(n_resamples)
    )
    ci_low = resampled_means[int(0.025 * n_resamples)]
    ci_high = resampled_means[int(0.975 * n_resamples) - 1]

    return DeltaStats(mean_delta, wins, losses, ties, n, ci_low, ci_high)
