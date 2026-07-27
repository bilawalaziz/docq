"""Golden-dataset and run-result models.

Schema v1 was a bare list of {question, ground_truth_answer, ground_truth_contexts}
with no chunk identifiers, which makes IR metrics impossible. v2 adds
relevant_chunk_ids plus provenance so runs can be compared over time.
"""

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = 2


def _normalize_id(value: Any) -> str:
    return str(value).strip().lower()


class GoldenItem(BaseModel):
    id: str
    question: str
    ground_truth_answer: str = ""
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    relevant_document_ids: list[str] = Field(default_factory=list)
    # Optional graded relevance; absent means binary (gain 1.0 per relevant id).
    relevance_grades: dict[str, float] = Field(default_factory=dict)
    # Kept verbatim so the generation-quality (Ragas) path keeps working.
    ground_truth_contexts: list[str] = Field(default_factory=list)
    source: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)

    @field_validator("relevant_chunk_ids", "relevant_document_ids", mode="after")
    @classmethod
    def _normalize_ids(cls, value: list[str]) -> list[str]:
        seen = set()
        out = []
        for item in value:
            normalized = _normalize_id(item)
            if normalized and normalized not in seen:
                seen.add(normalized)
                out.append(normalized)
        return out

    @field_validator("relevance_grades", mode="after")
    @classmethod
    def _normalize_grade_keys(cls, value: dict[str, float]) -> dict[str, float]:
        return {_normalize_id(k): float(v) for k, v in value.items()}

    @property
    def is_labeled(self) -> bool:
        """Whether this item can be scored with IR metrics at all."""
        return bool(self.relevant_chunk_ids)


class CorpusFingerprint(BaseModel):
    n_chunks: int = 0
    n_documents: int = 0
    latest_chunk_at: str | None = None


class GoldenDataset(BaseModel):
    schema_version: int = SCHEMA_VERSION
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    generator: dict[str, Any] = Field(default_factory=dict)
    corpus_fingerprint: CorpusFingerprint = Field(default_factory=CorpusFingerprint)
    items: list[GoldenItem] = Field(default_factory=list)

    @property
    def labeled_items(self) -> list[GoldenItem]:
        return [item for item in self.items if item.is_labeled]

    def __len__(self) -> int:
        return len(self.items)


class QueryOutcome(BaseModel):
    """One query's result under one retrieval configuration."""

    item_id: str
    question: str
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0
    error: str | None = None


class RunResult(BaseModel):
    config_name: str
    dataset_fingerprint: str
    corpus_fingerprint: CorpusFingerprint = Field(default_factory=CorpusFingerprint)
    started_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    outcomes: list[QueryOutcome] = Field(default_factory=list)
    aggregate: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    @property
    def n_scored(self) -> int:
        return sum(1 for o in self.outcomes if o.error is None)


class ComparisonResult(BaseModel):
    baseline: str
    dataset_fingerprint: str
    runs: list[RunResult] = Field(default_factory=list)
    # metric -> variant name -> paired stats
    deltas: dict[str, dict[str, dict[str, float]]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
