"""Recover chunk-id labels for a v1 golden set.

v1 stored ground truth as raw context text. The generator copied chunk text
verbatim, so the text can usually be matched back to the chunk it came from.
Where the same text was ingested more than once, every copy is labeled relevant.
"""

import re
from dataclasses import dataclass

from app.core.logging import get_logger
from evals.corpus import ChunkRow, content_key, fetch_all_chunks, fetch_fingerprint
from evals.schema import GoldenDataset, GoldenItem

logger = get_logger(__name__)

_WHITESPACE = re.compile(r"\s+")
PREFIX_LENGTH = 200


@dataclass
class MigrationStats:
    matched_exact: int = 0
    matched_normalized: int = 0
    matched_prefix: int = 0
    unmatched: int = 0

    def summary(self) -> str:
        return (
            f"exact={self.matched_exact} normalized={self.matched_normalized} "
            f"prefix={self.matched_prefix} unmatched={self.unmatched}"
        )


def _normalize(text: str) -> str:
    return _WHITESPACE.sub(" ", text or "").strip().lower()


class ChunkMatcher:
    """Finds the chunks a context string came from, progressively more loosely."""

    def __init__(self, chunks: list[ChunkRow]):
        self.by_exact: dict[str, list[str]] = {}
        self.by_content: dict[str, list[str]] = {}
        self.by_prefix: dict[str, list[str]] = {}
        for chunk in chunks:
            self.by_exact.setdefault(chunk.text, []).append(chunk.chunk_id)
            self.by_content.setdefault(content_key(chunk.text), []).append(chunk.chunk_id)
            prefix = _normalize(chunk.text)[:PREFIX_LENGTH]
            if prefix:
                self.by_prefix.setdefault(prefix, []).append(chunk.chunk_id)

    def match(self, context: str) -> tuple[list[str], str]:
        if not context:
            return [], "unmatched"
        if hit := self.by_exact.get(context):
            return sorted(hit), "exact"
        if hit := self.by_content.get(content_key(context)):
            return sorted(hit), "normalized"
        prefix = _normalize(context)[:PREFIX_LENGTH]
        if prefix and (hit := self.by_prefix.get(prefix)):
            return sorted(hit), "prefix"
        return [], "unmatched"


async def migrate_dataset(dataset: GoldenDataset) -> tuple[GoldenDataset, MigrationStats]:
    chunks = await fetch_all_chunks()
    if not chunks:
        raise RuntimeError("corpus is empty; ingest the documents before migrating")

    matcher = ChunkMatcher(chunks)
    document_of = {c.chunk_id: c.document_id for c in chunks}
    stats = MigrationStats()
    migrated: list[GoldenItem] = []

    for item in dataset.items:
        context = item.ground_truth_contexts[0] if item.ground_truth_contexts else ""
        chunk_ids, how = matcher.match(context)

        if how == "exact":
            stats.matched_exact += 1
        elif how == "normalized":
            stats.matched_normalized += 1
        elif how == "prefix":
            stats.matched_prefix += 1
        else:
            stats.unmatched += 1
            logger.warning(
                "could not locate source chunk; item left unlabeled",
                item_id=item.id,
                question=item.question[:80],
            )

        tags = [t for t in item.tags if t not in {"unlabeled", "schema-v1"}]
        tags.append("migrated-from-v1")
        if not chunk_ids:
            tags.append("unlabeled")

        migrated.append(
            item.model_copy(
                update={
                    "relevant_chunk_ids": chunk_ids,
                    "relevant_document_ids": sorted(
                        {document_of[c] for c in chunk_ids if c in document_of}
                    ),
                    "source": {**item.source, "matched_by": how},
                    "tags": tags,
                }
            )
        )

    logger.info("migration complete", summary=stats.summary())
    return (
        GoldenDataset(
            generator={**dataset.generator, "migrated_from_schema": dataset.schema_version},
            corpus_fingerprint=await fetch_fingerprint(),
            items=migrated,
        ),
        stats,
    )
