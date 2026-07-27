"""The answer-quality report, which now has two sections that appear conditionally."""

import importlib.util
import math
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py"


@pytest.fixture(scope="module")
def evaluate():
    spec = importlib.util.spec_from_file_location("evaluate_script", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def report(evaluate, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "REPORT_PATH", tmp_path / "generation.md")

    def write(reference_means, n=4, n_referenced=4):
        judge_means = dict.fromkeys(evaluate.METRIC_NAMES, 0.8)
        evaluate.write_report(judge_means, reference_means, "local", n, n_referenced)
        return (tmp_path / "generation.md").read_text()

    return write


def full_reference_means():
    return {"rouge1_f": 0.55, "rouge2_f": 0.31, "rougeL_f": 0.5, "bertscore_f": 0.91}


class TestWriteReport:
    def test_includes_the_reference_section_when_anything_was_scored(self, report):
        text = report(full_reference_means())

        assert "Against the reference answer" in text
        assert "0.550" in text

    def test_omits_the_reference_section_when_nothing_had_a_reference(self, report):
        text = report({}, n=4, n_referenced=0)

        assert "Against the reference answer" not in text
        assert "Judged against the retrieved context" in text

    def test_says_how_many_questions_were_scorable(self, report):
        # The distinction that stops a partial score reading as a full one.
        text = report(full_reference_means(), n=10, n_referenced=3)

        assert "3 of 10" in text

    def test_carries_the_bertscore_caveat(self, report):
        # The number sits high by construction; the report must not present it
        # as comparable to a published figure.
        text = report(full_reference_means())

        assert "not comparable to published figures" in text

    def test_undefined_metrics_render_as_not_available(self, report):
        text = report({**full_reference_means(), "rouge2_f": math.nan})

        assert "| Rouge2 F | n/a |" in text


class TestFmt:
    def test_nan(self, evaluate):
        assert evaluate._fmt(math.nan) == "n/a"

    def test_none(self, evaluate):
        assert evaluate._fmt(None) == "n/a"

    def test_value(self, evaluate):
        assert evaluate._fmt(0.5) == "0.500"
