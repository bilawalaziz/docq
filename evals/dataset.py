"""Loading and validating the golden question set."""

import hashlib
import json
from pathlib import Path
from typing import Any

from evals.schema import SCHEMA_VERSION, GoldenDataset, GoldenItem

DEFAULT_DATASET_PATH = Path(__file__).parent / "datasets" / "golden.json"


class DatasetError(Exception):
    """Raised when a dataset cannot be loaded or is unusable for scoring."""


def _coerce_v1_item(raw: dict[str, Any], index: int) -> GoldenItem:
    """v1 had no ids and no chunk labels, so the item loads as unlabeled."""
    return GoldenItem(
        id=raw.get("id") or f"q-{index:04d}",
        question=raw["question"],
        ground_truth_answer=raw.get("ground_truth_answer", ""),
        ground_truth_contexts=raw.get("ground_truth_contexts", []),
        tags=["schema-v1", "unlabeled"],
    )


def load_dataset(path: str | Path | None = None) -> GoldenDataset:
    """Read a golden set, accepting both the v1 list and the v2 object."""
    path = Path(path) if path else DEFAULT_DATASET_PATH
    if not path.exists():
        raise DatasetError(f"golden dataset not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"golden dataset is not valid JSON: {path}: {exc}") from exc

    if isinstance(raw, list):
        return GoldenDataset(
            schema_version=1,
            items=[_coerce_v1_item(item, i) for i, item in enumerate(raw)],
        )

    if not isinstance(raw, dict):
        raise DatasetError(
            f"expected a list (v1) or object (v{SCHEMA_VERSION}), got {type(raw).__name__}"
        )
    return GoldenDataset.model_validate(raw)


def save_dataset(dataset: GoldenDataset, path: str | Path | None = None) -> Path:
    path = Path(path) if path else DEFAULT_DATASET_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dataset.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def fingerprint(dataset: GoldenDataset) -> str:
    """Stable hash of the scoring-relevant content.

    Two runs are only comparable if this matches; regenerating the questions or
    relabelling changes it, editing unrelated metadata does not.
    """
    payload = [
        {
            "id": item.id,
            "question": item.question,
            "relevant_chunk_ids": sorted(item.relevant_chunk_ids),
        }
        for item in sorted(dataset.items, key=lambda i: i.id)
    ]
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def require_labeled(dataset: GoldenDataset, allow_unlabeled: bool = False) -> list[GoldenItem]:
    """Return the items that can be scored, refusing a fully unlabeled set.

    Silently reporting recall@k = 0.0 across the board because no item carries
    chunk ids is the worst failure mode for this pipeline, so it is an error.
    """
    labeled = dataset.labeled_items
    if labeled:
        return labeled
    if allow_unlabeled:
        return []
    raise DatasetError(
        f"no items carry relevant_chunk_ids (schema v{dataset.schema_version}, "
        f"{len(dataset)} items). IR metrics need chunk-level labels: run "
        "`python -m evals.cli migrate` to backfill them, or `generate` for a new set."
    )
