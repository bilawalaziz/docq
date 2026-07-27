"""Choosing the confidence threshold from the labelled set instead of guessing.

A cutoff is a trade: every point of threshold buys prompt tokens and costs
recall. The only honest way to set one is to measure both against queries whose
right answers are known, which is what the golden set is for.

The distinction that matters is between the two kinds of abstention. A query
where retrieval found nothing relevant *should* abstain — that is the saving,
and the alternative is paying a model to invent something. A query where
retrieval did find the answer and the cutoff threw it away is a regression, and
it is the number to watch as the threshold climbs.

Recall here is measured against what retrieval actually returned, not against
the corpus. The cutoff cannot be blamed for a chunk retrieval never fetched,
and mixing the two would hide the cost of the threshold behind the retriever's
own ceiling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_THRESHOLDS = (0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)

# Rough token estimate for English prose. Good enough to size a saving; not a
# substitute for the tokenizer if the number is going in front of finance.
CHARS_PER_TOKEN = 4


@dataclass
class QueryObservation:
    """One golden query's retrieved chunks, with what was known about them."""

    item_id: str
    relevances: list[float | None] = field(default_factory=list)
    is_relevant: list[bool] = field(default_factory=list)
    chunk_chars: list[int] = field(default_factory=list)

    @property
    def relevant_retrieved(self) -> int:
        return sum(self.is_relevant)


@dataclass
class ThresholdRow:
    threshold: float
    chunks_kept: int
    chunks_dropped: int
    relevant_kept: int
    relevant_retrieved: int
    queries_abstained: int
    false_abstentions: int
    tokens_saved: int
    queries: int

    @property
    def recall_retained(self) -> float | None:
        """None, not 1.0, when the golden set retrieved nothing relevant at
        all — there is no recall to retain and claiming perfection would be
        the most flattering possible reading of a broken run."""
        if self.relevant_retrieved == 0:
            return None
        return self.relevant_kept / self.relevant_retrieved

    @property
    def drop_rate(self) -> float | None:
        total = self.chunks_kept + self.chunks_dropped
        return (self.chunks_dropped / total) if total else None

    def as_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "chunks_kept": self.chunks_kept,
            "chunks_dropped": self.chunks_dropped,
            "drop_rate": self.drop_rate,
            "recall_retained": self.recall_retained,
            "relevant_kept": self.relevant_kept,
            "relevant_retrieved": self.relevant_retrieved,
            "queries": self.queries,
            "queries_abstained": self.queries_abstained,
            "false_abstentions": self.false_abstentions,
            "tokens_saved": self.tokens_saved,
        }


def sweep(
    observations: list[QueryObservation],
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> list[ThresholdRow]:
    return [_score(observations, t) for t in thresholds]


def _score(observations: list[QueryObservation], threshold: float) -> ThresholdRow:
    kept = dropped = relevant_kept = relevant_total = 0
    abstained = false_abstentions = 0
    chars_saved = 0

    for observation in observations:
        survivors = 0
        for index, relevance in enumerate(observation.relevances):
            relevant = (
                observation.is_relevant[index]
                if index < len(observation.is_relevant)
                else False
            )
            chars = (
                observation.chunk_chars[index]
                if index < len(observation.chunk_chars)
                else 0
            )
            relevant_total += relevant

            # None means the retriever gave no absolute score. It is kept, in
            # line with the runtime filter, so the sweep predicts what would
            # actually happen rather than a stricter hypothetical.
            if relevance is None or relevance >= threshold:
                kept += 1
                survivors += 1
                relevant_kept += relevant
            else:
                dropped += 1
                chars_saved += chars

        if observation.relevances and survivors == 0:
            abstained += 1
            # The whole generation is skipped, so its context is saved too.
            chars_saved += sum(observation.chunk_chars)
            if observation.relevant_retrieved:
                false_abstentions += 1

    return ThresholdRow(
        threshold=threshold,
        chunks_kept=kept,
        chunks_dropped=dropped,
        relevant_kept=relevant_kept,
        relevant_retrieved=relevant_total,
        queries_abstained=abstained,
        false_abstentions=false_abstentions,
        tokens_saved=chars_saved // CHARS_PER_TOKEN,
        queries=len(observations),
    )


def recommend(rows: list[ThresholdRow], min_recall: float = 0.99) -> ThresholdRow | None:
    """The highest threshold that keeps recall at or above ``min_recall`` and
    never abstains on a query retrieval actually answered.

    Returns None when no threshold clears both bars, which is a real answer:
    on this corpus, with this retriever, an absolute cutoff costs recall from
    the first notch and should be left off.
    """
    eligible = [
        row
        for row in rows
        if row.false_abstentions == 0
        and row.recall_retained is not None
        and row.recall_retained >= min_recall
    ]
    return max(eligible, key=lambda row: row.threshold) if eligible else None


def render(rows: list[ThresholdRow], recommended: ThresholdRow | None = None) -> str:
    header = (
        f"{'threshold':>10}  {'kept':>6}  {'dropped':>8}  {'drop%':>7}  "
        f"{'recall':>7}  {'abstain':>8}  {'false':>6}  {'tok saved':>10}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        recall = "n/a" if row.recall_retained is None else f"{row.recall_retained:.3f}"
        drop = "n/a" if row.drop_rate is None else f"{row.drop_rate:6.1%}"
        marker = " <-" if recommended is not None and row is recommended else ""
        lines.append(
            f"{row.threshold:>10.4f}  {row.chunks_kept:>6}  {row.chunks_dropped:>8}  "
            f"{drop:>7}  {recall:>7}  {row.queries_abstained:>8}  "
            f"{row.false_abstentions:>6}  {row.tokens_saved:>10}{marker}"
        )

    lines.append("")
    if recommended is None:
        lines.append(
            "No threshold holds recall without abstaining on an answerable "
            "query. Leave confidence_min_relevance at 0.0."
        )
    else:
        lines.append(
            f"Suggested confidence_min_relevance = {recommended.threshold} "
            f"(drops {recommended.chunks_dropped} chunks, "
            f"~{recommended.tokens_saved} prompt tokens, no recall lost)."
        )
    lines.append(
        "'false' counts queries where retrieval found a relevant chunk and the "
        "cutoff discarded it. Any value above zero is a regression, not a saving."
    )
    return "\n".join(lines)
