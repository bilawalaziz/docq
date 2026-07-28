"""Command line entry point for the evaluation pipeline.

    python -m evals.cli generate --per-doc 3
    python -m evals.cli migrate --input data/eval_dataset.json
    python -m evals.cli inspect
"""

import argparse
import asyncio
import sys
from pathlib import Path

from evals.dataset import DEFAULT_DATASET_PATH, load_dataset, save_dataset


async def _generate(args) -> int:
    from evals.generate import generate_dataset

    dataset = await generate_dataset(per_doc=args.per_doc, model=args.model)
    if not dataset.items:
        print("No questions were generated. Is the corpus ingested?", file=sys.stderr)
        return 1

    path = save_dataset(dataset, args.output)
    overlaps = [
        item.source.get("lexical_overlap", 0.0)
        for item in dataset.items
        if "lexical_overlap" in item.source
    ]
    print(f"Wrote {len(dataset.items)} questions to {path}")
    if overlaps:
        print(f"Mean lexical overlap with source: {sum(overlaps) / len(overlaps):.2f}")
    return 0


async def _migrate(args) -> int:
    from evals.migrate import migrate_dataset

    dataset = load_dataset(args.input)
    migrated, stats = await migrate_dataset(dataset)
    path = save_dataset(migrated, args.output)

    print(f"Migrated {len(migrated.items)} items -> {path}")
    print(f"  {stats.summary()}")
    if stats.unmatched:
        print(
            f"  {stats.unmatched} item(s) could not be matched to a chunk and stay "
            "unlabeled; they are skipped when scoring retrieval."
        )
    return 0


async def _run(args) -> int:
    from evals.compare import check_configs_comparable, compare
    from evals.configs import resolve
    from evals.report import DEFAULT_REPORT_DIR, render_comparison, save_json, save_markdown
    from evals.runner import run_configs

    if args.track:
        # Checked before retrieval starts rather than after, so a missing extra
        # does not surface at the end of a run that took minutes.
        from evals.tracking import ensure_available

        try:
            ensure_available()
        except ImportError as exc:
            print(exc, file=sys.stderr)
            return 1

    configs = resolve([c.strip() for c in args.configs.split(",") if c.strip()])
    skipped = [c.name for c in configs if c.requires_network and not args.allow_network]
    if skipped:
        print(f"Skipping network-dependent configs (pass --allow-network): {skipped}")
        configs = [c for c in configs if c.name not in skipped]
    if not configs:
        print("No configurations left to run.", file=sys.stderr)
        return 1

    dataset = load_dataset(args.input)
    runs = await run_configs(
        configs, dataset, use_content_grouping=not args.no_content_grouping
    )
    comparison = compare(runs, baseline_name=args.baseline)
    comparison.warnings.extend(check_configs_comparable(configs))

    print()
    print(render_comparison(comparison))

    out_dir = Path(args.output_dir or DEFAULT_REPORT_DIR)
    save_json(comparison, out_dir / "latest.json")
    path = save_markdown(comparison, out_dir / "latest.md")
    print(f"Report written to {path}")

    # After the reports are on disk: those are the authoritative output, and
    # tracking is not allowed to cost them.
    if args.track:
        from evals.tracking import log_comparison

        run_id = log_comparison(
            comparison,
            configs,
            experiment=args.experiment,
            tracking_uri=args.tracking_uri,
        )
        if run_id:
            print(f"Logged to MLflow experiment {args.experiment!r} as run {run_id}")
        else:
            print("MLflow tracking failed; see the log. Reports above are unaffected.")
    return 0


async def _cutoff(args) -> int:
    """Sweep confidence thresholds against the labelled set.

    Uses one retrieval configuration and reads each chunk's absolute relevance,
    so the numbers describe the setup that will actually run in production. A
    threshold calibrated against a reranked run does not transfer to an
    unreranked one; the two signals are on different scales.
    """
    from evals.configs import build_retriever, resolve
    from evals.corpus import RelevanceIndex, fetch_all_chunks
    from evals.cutoff import QueryObservation, recommend, render, sweep
    from evals.dataset import require_labeled
    from evals.wrappers import disable_builtin_reranker

    configs = resolve([args.config])
    config = configs[0]
    if config.requires_network and not args.allow_network:
        print(
            f"{config.name} needs network access; pass --allow-network.",
            file=sys.stderr,
        )
        return 1

    dataset = load_dataset(args.input)
    items = require_labeled(dataset)
    if not items:
        print("No labelled items in the dataset.", file=sys.stderr)
        return 1

    # Same discipline as `run`: the retrievers rerank on their own via a module
    # singleton, so leaving that on would rerank twice and calibrate against a
    # configuration that never runs.
    disable_builtin_reranker()

    index = None
    if not args.no_content_grouping:
        index = RelevanceIndex.from_chunks(await fetch_all_chunks())
    retriever = build_retriever(config, {})

    observations = []
    for item in items:
        relevant = item.relevant_chunk_ids
        if index is not None:
            relevant = index.expand(relevant)
        relevant = set(relevant)

        chunks = await retriever.retrieve(item.question, top_k=args.top_k)
        observations.append(
            QueryObservation(
                item_id=item.id,
                relevances=[getattr(c, "relevance", None) for c in chunks],
                is_relevant=[c.chunk_id.lower() in relevant for c in chunks],
                chunk_chars=[len(c.text) for c in chunks],
            )
        )

    thresholds = tuple(sorted({float(t) for t in args.thresholds.split(",") if t}))
    rows = sweep(observations, thresholds)
    best = recommend(rows, min_recall=args.min_recall)

    print()
    print(f"Confidence cutoff sweep — config {config.name!r}, top_k={args.top_k}")
    print()
    print(render(rows, best))
    return 0


async def _inspect(args) -> int:
    dataset = load_dataset(args.input)
    labeled = dataset.labeled_items

    print(f"Dataset:        {args.input or DEFAULT_DATASET_PATH}")
    print(f"Schema version: {dataset.schema_version}")
    print(f"Items:          {len(dataset)} ({len(labeled)} labeled for retrieval scoring)")
    if dataset.corpus_fingerprint.n_chunks:
        fp = dataset.corpus_fingerprint
        print(f"Corpus:         {fp.n_chunks} chunks across {fp.n_documents} documents")

    overlaps = [
        item.source["lexical_overlap"]
        for item in dataset.items
        if "lexical_overlap" in item.source
    ]
    if overlaps:
        print(f"Lexical overlap: mean {sum(overlaps) / len(overlaps):.2f}")

    if len(labeled) < 30:
        print(
            f"\nWarning: only {len(labeled)} labeled items. Differences between "
            "retrieval configurations will not be statistically meaningful; aim for 30+."
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    from evals.cutoff import DEFAULT_THRESHOLDS
    from evals.tracking import DEFAULT_EXPERIMENT, DEFAULT_TRACKING_URI

    parser = argparse.ArgumentParser(prog="evals", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("generate", help="build a golden set from the ingested corpus")
    generate.add_argument("--per-doc", type=int, default=3, help="questions per document")
    generate.add_argument(
        "--model",
        default=None,
        help="ollama model for question generation; a larger model than the "
        "serving default is recommended (e.g. mistral)",
    )
    generate.add_argument("--output", default=None, help="destination JSON path")
    generate.set_defaults(func=_generate)

    migrate = sub.add_parser("migrate", help="add chunk-id labels to a v1 golden set")
    migrate.add_argument("--input", required=True, help="existing v1 dataset")
    migrate.add_argument("--output", default=None, help="destination JSON path")
    migrate.set_defaults(func=_migrate)

    run = sub.add_parser("run", help="score retrieval configurations on the golden set")
    run.add_argument(
        "--configs",
        default="hybrid-pool-only,hybrid-minilm,hybrid-bge",
        help="comma-separated config names",
    )
    run.add_argument("--baseline", default=None, help="config to compare against")
    run.add_argument("--input", default=None, help="golden dataset path")
    run.add_argument("--output-dir", default=None)
    run.add_argument(
        "--allow-network",
        action="store_true",
        help="include configs that call external services (cohere, colbert)",
    )
    run.add_argument(
        "--no-content-grouping",
        action="store_true",
        help="score raw chunk ids without grouping duplicated content",
    )
    run.add_argument(
        "--track",
        action="store_true",
        help="log the comparison to MLflow (needs the 'tracking' extra)",
    )
    run.add_argument(
        "--experiment",
        default=DEFAULT_EXPERIMENT,
        help="MLflow experiment name",
    )
    run.add_argument(
        "--tracking-uri",
        default=None,
        help=f"MLflow tracking URI; defaults to $MLFLOW_TRACKING_URI or {DEFAULT_TRACKING_URI}",
    )
    run.set_defaults(func=_run)

    cutoff = sub.add_parser(
        "cutoff", help="calibrate the confidence threshold against the golden set"
    )
    cutoff.add_argument(
        "--config",
        default="hybrid-minilm",
        help="retrieval configuration to calibrate for; a threshold measured "
        "with a reranker does not transfer to one without",
    )
    cutoff.add_argument("--input", default=None, help="golden dataset path")
    cutoff.add_argument("--top-k", type=int, default=5)
    cutoff.add_argument(
        "--thresholds",
        default=",".join(str(t) for t in DEFAULT_THRESHOLDS),
        help="comma-separated thresholds to try",
    )
    cutoff.add_argument(
        "--min-recall",
        type=float,
        default=0.99,
        help="recall the recommendation must retain, measured against what "
        "retrieval returned",
    )
    cutoff.add_argument("--allow-network", action="store_true")
    cutoff.add_argument("--no-content-grouping", action="store_true")
    cutoff.set_defaults(func=_cutoff)

    inspect = sub.add_parser("inspect", help="summarize a golden set")
    inspect.add_argument("--input", default=None)
    inspect.set_defaults(func=_inspect)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
