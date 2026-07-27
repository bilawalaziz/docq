"""Read-only access to the ingested corpus.

Also handles duplicate content. The same PDF can be ingested more than once
under different document ids, which breaks IR metrics in both directions:
recall looks worse (only one of N identical copies is labeled relevant) and
precision looks better (several top-k slots hold the same text). Grouping
chunks by normalized text fixes both.
"""

import hashlib
import re
from dataclasses import dataclass, field

from sqlalchemy import func, select

from app.db.models import Document, DocumentChunk
from app.db.session import AsyncSessionLocal
from app.core.logging import get_logger
from evals.schema import CorpusFingerprint

logger = get_logger(__name__)

_WHITESPACE = re.compile(r"\s+")


def content_key(text: str) -> str:
    """Stable key for chunk text, ignoring whitespace and case differences."""
    return hashlib.sha1(
        _WHITESPACE.sub(" ", text or "").strip().lower().encode("utf-8")
    ).hexdigest()


@dataclass
class ChunkRow:
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    filename: str = ""


@dataclass
class RelevanceIndex:
    """Maps chunk ids onto content-equivalence classes."""

    canonical_of: dict[str, str] = field(default_factory=dict)
    members_of: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_chunks(cls, chunks: list[ChunkRow]) -> "RelevanceIndex":
        by_content: dict[str, list[str]] = {}
        for chunk in chunks:
            by_content.setdefault(content_key(chunk.text), []).append(chunk.chunk_id)

        canonical_of: dict[str, str] = {}
        members_of: dict[str, list[str]] = {}
        for ids in by_content.values():
            # Sorting makes the representative deterministic across runs.
            group = sorted(ids)
            canonical = group[0]
            members_of[canonical] = group
            for chunk_id in group:
                canonical_of[chunk_id] = canonical
        return cls(canonical_of=canonical_of, members_of=members_of)

    def expand(self, chunk_ids: list[str]) -> list[str]:
        """Add every duplicate of a labeled chunk to the relevant set.

        Retrieving a different copy of the right text is a hit, not a miss.
        """
        expanded: list[str] = []
        seen: set[str] = set()
        for chunk_id in chunk_ids:
            canonical = self.canonical_of.get(chunk_id, chunk_id)
            for member in self.members_of.get(canonical, [chunk_id]):
                if member not in seen:
                    seen.add(member)
                    expanded.append(member)
        return expanded

    def canonicalize(self, chunk_ids: list[str]) -> list[str]:
        """Collapse duplicate content in a ranking, keeping the best-ranked copy.

        Without this, three copies of one chunk occupy three of five slots and
        precision@5 reads 0.6 for what a user sees as a single result.
        """
        out: list[str] = []
        seen: set[str] = set()
        for chunk_id in chunk_ids:
            canonical = self.canonical_of.get(chunk_id, chunk_id)
            if canonical not in seen:
                seen.add(canonical)
                out.append(chunk_id)
        return out

    @property
    def n_duplicate_groups(self) -> int:
        return sum(1 for members in self.members_of.values() if len(members) > 1)


async def fetch_all_chunks() -> list[ChunkRow]:
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.chunk_index,
                DocumentChunk.text,
                Document.filename,
            ).join(Document, Document.id == DocumentChunk.document_id)
        )
        return [
            ChunkRow(
                chunk_id=str(row.id).lower(),
                document_id=str(row.document_id).lower(),
                chunk_index=row.chunk_index,
                text=row.text,
                filename=row.filename or "",
            )
            for row in result
        ]


async def fetch_document_chunks(document_id: str, limit: int | None = None) -> list[ChunkRow]:
    """Chunks for one document in reading order.

    Ordered by chunk_index, not id: ids are random UUIDs, so ordering by them
    samples arbitrary chunks rather than the start of the document.
    """
    async with AsyncSessionLocal() as session:
        query = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.chunk_index,
                DocumentChunk.text,
                Document.filename,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        )
        if limit:
            query = query.limit(limit)
        result = await session.execute(query)
        return [
            ChunkRow(
                chunk_id=str(row.id).lower(),
                document_id=str(row.document_id).lower(),
                chunk_index=row.chunk_index,
                text=row.text,
                filename=row.filename or "",
            )
            for row in result
        ]


async def fetch_document_ids() -> list[str]:
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(DocumentChunk.document_id).distinct())
        return [str(doc_id).lower() for doc_id in result.scalars().all()]


async def fetch_fingerprint() -> CorpusFingerprint:
    async with AsyncSessionLocal() as session:
        n_chunks = (
            await session.execute(select(func.count()).select_from(DocumentChunk))
        ).scalar_one()
        n_documents = (
            await session.execute(select(func.count()).select_from(Document))
        ).scalar_one()
        latest = (
            await session.execute(select(func.max(DocumentChunk.created_at)))
        ).scalar_one()
    return CorpusFingerprint(
        n_chunks=n_chunks,
        n_documents=n_documents,
        latest_chunk_at=latest.isoformat() if latest else None,
    )
