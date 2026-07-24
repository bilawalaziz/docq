import json

import pytest

from evals.dataset import (
    DatasetError,
    fingerprint,
    load_dataset,
    require_labeled,
    save_dataset,
)
from evals.schema import GoldenDataset, GoldenItem

V1_PAYLOAD = [
    {
        "question": "What is the powerhouse of the cell?",
        "ground_truth_answer": "The mitochondria.",
        "ground_truth_contexts": ["The mitochondria is the powerhouse of the cell."],
    }
]

V2_PAYLOAD = {
    "schema_version": 2,
    "items": [
        {
            "id": "q-0001",
            "question": "What is the powerhouse of the cell?",
            "ground_truth_answer": "The mitochondria.",
            "relevant_chunk_ids": ["ABC-123"],
            "ground_truth_contexts": ["..."],
        }
    ],
}


def write(tmp_path, payload, name="golden.json"):
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestLoading:
    def test_loads_v2(self, tmp_path):
        dataset = load_dataset(write(tmp_path, V2_PAYLOAD))

        assert dataset.schema_version == 2
        assert dataset.items[0].relevant_chunk_ids == ["abc-123"]
        assert dataset.items[0].is_labeled

    def test_loads_v1_list_as_unlabeled(self, tmp_path):
        dataset = load_dataset(write(tmp_path, V1_PAYLOAD))

        assert dataset.schema_version == 1
        assert dataset.items[0].id == "q-0000"
        assert dataset.items[0].is_labeled is False
        # v1 context text is preserved so the generation harness still works
        assert dataset.items[0].ground_truth_contexts

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(DatasetError, match="not found"):
            load_dataset(tmp_path / "nope.json")

    def test_invalid_json_raises(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")

        with pytest.raises(DatasetError, match="not valid JSON"):
            load_dataset(path)

    def test_unexpected_toplevel_type_raises(self, tmp_path):
        with pytest.raises(DatasetError):
            load_dataset(write(tmp_path, "a string"))

    def test_round_trips_through_save(self, tmp_path):
        original = load_dataset(write(tmp_path, V2_PAYLOAD))
        path = save_dataset(original, tmp_path / "out.json")

        assert load_dataset(path).items == original.items


class TestIdNormalization:
    def test_ids_are_lowercased_and_stripped(self):
        item = GoldenItem(
            id="q1", question="?", relevant_chunk_ids=["  ABC-123 ", "abc-123"]
        )
        # also deduped, so one chunk cannot be counted twice
        assert item.relevant_chunk_ids == ["abc-123"]

    def test_blank_ids_dropped(self):
        item = GoldenItem(id="q1", question="?", relevant_chunk_ids=["", "  ", "x"])
        assert item.relevant_chunk_ids == ["x"]

    def test_grade_keys_normalized(self):
        item = GoldenItem(
            id="q1", question="?", relevance_grades={"ABC": 2, "def": 1.0}
        )
        assert item.relevance_grades == {"abc": 2.0, "def": 1.0}


class TestFingerprint:
    def test_stable_across_item_order(self):
        a = GoldenDataset(items=[GoldenItem(id="b", question="2"), GoldenItem(id="a", question="1")])
        b = GoldenDataset(items=[GoldenItem(id="a", question="1"), GoldenItem(id="b", question="2")])

        assert fingerprint(a) == fingerprint(b)

    def test_changes_when_labels_change(self):
        base = GoldenDataset(items=[GoldenItem(id="a", question="1")])
        relabeled = GoldenDataset(
            items=[GoldenItem(id="a", question="1", relevant_chunk_ids=["c1"])]
        )

        assert fingerprint(base) != fingerprint(relabeled)

    def test_ignores_unrelated_metadata(self):
        a = GoldenDataset(items=[GoldenItem(id="a", question="1")], generator={"llm": "x"})
        b = GoldenDataset(items=[GoldenItem(id="a", question="1")], generator={"llm": "y"})

        assert fingerprint(a) == fingerprint(b)


class TestRequireLabeled:
    def test_returns_only_labeled_items(self):
        dataset = GoldenDataset(
            items=[
                GoldenItem(id="a", question="1", relevant_chunk_ids=["c1"]),
                GoldenItem(id="b", question="2"),
            ]
        )

        assert [i.id for i in require_labeled(dataset)] == ["a"]

    def test_fully_unlabeled_raises_rather_than_scoring_zero(self):
        dataset = GoldenDataset(items=[GoldenItem(id="a", question="1")])

        with pytest.raises(DatasetError, match="chunk-level labels"):
            require_labeled(dataset)

    def test_unlabeled_allowed_when_opted_in(self):
        dataset = GoldenDataset(items=[GoldenItem(id="a", question="1")])

        assert require_labeled(dataset, allow_unlabeled=True) == []
