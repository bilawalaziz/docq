"""Command line entry point for the evaluation pipeline.

    python -m evals.cli generate --per-doc 3
    python -m evals.cli migrate --input data/eval_dataset.json
    python -m evals.cli inspect
"""

import argparse
import asyncio
import sys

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

    inspect = sub.add_parser("inspect", help="summarize a golden set")
    inspect.add_argument("--input", default=None)
    inspect.set_defaults(func=_inspect)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
