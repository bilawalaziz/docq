"""Runs a golden set through a retrieval configuration and scores the results.

No LLM is involved: this measures retrieval alone, so it is fast, deterministic
and isolates whether retrieval is the bottleneck before generation is judged.
"""

import time

from app.core.logging import get_logger
from evals.configs import RetrievalConfig, build_retriever
from evals.corpus import RelevanceIndex
from evals.dataset import fingerprint, require_labeled
from evals.metrics import evaluate_query, mean_metrics
from evals.schema import CorpusFingerprint, GoldenDataset, QueryOutcome, RunResult
from evals.wrappers import disable_builtin_reranker

logger = get_logger(__name__)

DEFAULT_KS = (1, 3, 5, 10)
MIN_ITEMS_FOR_COMPARISON = 30


async def run_config(
    config: RetrievalConfig,
    dataset: GoldenDataset,
    index: RelevanceIndex | None = None,
    cache: dict | None = None,
    ks: tuple[int, ...] = DEFAULT_KS,
    corpus_fingerprint: CorpusFingerprint | None = None,
) -> RunResult:
    items = require_labeled(dataset)
    retriever = build_retriever(config, cache)
    max_k = max(ks)

    outcomes: list[QueryOutcome] = []
    for item in items:
        relevant = item.relevant_chunk_ids
        if index is not None:
            # Every copy of a relevant chunk counts as relevant; retrieving a
            # duplicate of the right text is a hit, not a miss.
            relevant = index.expand(relevant)

        started = time.perf_counter()
        error = None
        retrieved: list[str] = []
        try:
            chunks = await retriever.retrieve(item.question, top_k=max_k)
            retrieved = [c.chunk_id.lower() for c in chunks]
            if index is not None:
                # Collapse duplicate content so repeated text cannot occupy
                # several slots and inflate precision.
                retrieved = index.canonicalize(retrieved)
        except Exception as exc:
            error = str(exc)
            logger.exception("retrieval failed", config=config.name, item=item.id)
        latency_ms = (time.perf_counter() - started) * 1000

        outcomes.append(
            QueryOutcome(
                item_id=item.id,
                question=item.question,
                retrieved_chunk_ids=retrieved,
                relevant_chunk_ids=relevant,
                metrics=(
                    evaluate_query(
                        retrieved, relevant, ks=ks, grades=item.relevance_grades or None
                    )
                    if error is None
                    else {}
                ),
                latency_ms=latency_ms,
                error=error,
            )
        )

    aggregate = mean_metrics([o.metrics for o in outcomes if o.error is None])
    aggregate["latency_ms_mean"] = (
        sum(o.latency_ms for o in outcomes) / len(outcomes) if outcomes else 0.0
    )

    notes = []
    if len(items) < MIN_ITEMS_FOR_COMPARISON:
        notes.append(
            f"Only {len(items)} labeled items. Differences between configurations "
            "at this size are not statistically meaningful; aim for "
            f"{MIN_ITEMS_FOR_COMPARISON}+."
        )
    failures = sum(1 for o in outcomes if o.error)
    if failures:
        notes.append(f"{failures} queries failed and were excluded from the averages.")

    logger.info(
        "config evaluated",
        config=config.name,
        items=len(items),
        recall_at_5=round(aggregate.get("recall@5", float("nan")), 3),
        ndcg_at_5=round(aggregate.get("ndcg@5", float("nan")), 3),
    )

    return RunResult(
        config_name=config.name,
        dataset_fingerprint=fingerprint(dataset),
        corpus_fingerprint=corpus_fingerprint or dataset.corpus_fingerprint,
        outcomes=outcomes,
        aggregate=aggregate,
        notes=notes,
    )


async def run_configs(
    configs: list[RetrievalConfig],
    dataset: GoldenDataset,
    use_content_grouping: bool = True,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> list[RunResult]:
    """Run several configurations over one dataset, sharing the candidate cache."""
    disable_builtin_reranker()

    index = None
    if use_content_grouping:
        from evals.corpus import fetch_all_chunks

        chunks = await fetch_all_chunks()
        index = RelevanceIndex.from_chunks(chunks)
        if index.n_duplicate_groups:
            logger.info(
                "corpus contains duplicated content; labels expanded and rankings "
                "collapsed so it does not distort metrics",
                duplicate_groups=index.n_duplicate_groups,
            )

    cache: dict = {}
    return [
        await run_config(config, dataset, index=index, cache=cache, ks=ks)
        for config in configs
    ]
