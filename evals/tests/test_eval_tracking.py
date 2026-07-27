"""Tracking is exercised against a real MLflow sqlite store in a tmpdir.

Mocking the client would assert that we call the functions we wrote down, not
that MLflow accepts what we send it — and what MLflow rejects (metric names
containing '@') is exactly the failure mode worth a test.
"""

import json

import pytest

from evals.configs import RetrievalConfig
from evals.schema import ComparisonResult, CorpusFingerprint, QueryOutcome, RunResult
from evals.tracking import log_comparison, metric_name

mlflow = pytest.importorskip("mlflow", reason="needs the 'tracking' extra")


def make_run(name, scores, latency=10.0):
    return RunResult(
        config_name=name,
        dataset_fingerprint="fp1",
        corpus_fingerprint=CorpusFingerprint(n_chunks=42, n_documents=3),
        outcomes=[
            QueryOutcome(item_id=f"q{i}", question="?", metrics={"recall@5": s})
            for i, s in enumerate(scores)
        ],
        aggregate={"recall@5": sum(scores) / len(scores), "latency_ms_mean": latency},
    )


def make_comparison(**kwargs):
    base = make_run("hybrid-pool-only", [0.0, 1.0])
    variant = make_run("hybrid-bge", [1.0, 1.0], latency=90.0)
    return ComparisonResult(
        baseline="hybrid-pool-only",
        dataset_fingerprint="fp1",
        runs=[base, variant],
        deltas={
            "recall@5": {
                "hybrid-bge": {
                    "mean_delta": 0.5,
                    "wins": 1.0,
                    "losses": 0.0,
                    "ties": 1.0,
                    "n": 2.0,
                    "ci_low": -0.1,
                    "ci_high": 1.0,
                }
            }
        },
        **kwargs,
    )


@pytest.fixture(scope="module")
def tracking(tmp_path_factory):
    """One backend for the module: creating the schema costs ~15s per database."""
    root = tmp_path_factory.mktemp("mlflow")
    return f"sqlite:///{root / 'mlflow.db'}", root / "artifacts"


@pytest.fixture
def store(tracking, request):
    """Log a comparison into this test's own experiment, and query it back."""
    tracking_uri, artifact_root = tracking

    def log(comparison, configs=None):
        client = mlflow.MlflowClient(tracking_uri=tracking_uri)
        # Created up front with an explicit artifact location. A sqlite backend
        # defaults its artifact root to ./mlruns relative to the working
        # directory, so without this the suite writes hundreds of files into
        # the repo every time it runs.
        client.create_experiment(
            request.node.name,
            artifact_location=(artifact_root / request.node.name).as_uri(),
        )
        run_id = log_comparison(
            comparison,
            configs,
            experiment=request.node.name,
            tracking_uri=tracking_uri,
        )
        return run_id, client

    return log


class TestMetricName:
    def test_at_becomes_readable(self):
        # MLflow rejects '@' outright, so this is not cosmetic.
        assert metric_name("recall@5") == "recall_at_5"

    def test_leaves_valid_names_alone(self):
        assert metric_name("latency_ms_mean") == "latency_ms_mean"

    def test_mlflow_accepts_every_metric_the_harness_emits(self, store, tmp_path):
        run_id, client = store(make_comparison())
        assert run_id is not None


class TestLogComparison:
    def test_logs_a_nested_run_per_config(self, store):
        parent_id, client = store(make_comparison())

        children = client.search_runs(
            [client.get_run(parent_id).info.experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
        )
        assert {r.info.run_name for r in children} == {
            "hybrid-pool-only",
            "hybrid-bge",
        }

    def test_logs_config_params_from_the_registry(self, store):
        parent_id, client = store(make_comparison())

        child = _child(client, parent_id, "hybrid-bge")
        assert child.data.params["reranker"] == "bge"
        assert child.data.params["retriever"] == "hybrid"
        assert child.data.params["corpus_chunks"] == "42"

    def test_prefers_explicitly_passed_configs_over_the_registry(self, store):
        configs = [
            RetrievalConfig("hybrid-pool-only", reranker="noop"),
            RetrievalConfig("hybrid-bge", reranker="bge", top_k=25),
        ]
        parent_id, client = store(make_comparison(), configs=configs)

        assert _child(client, parent_id, "hybrid-bge").data.params["top_k"] == "25"

    def test_logs_sanitized_aggregate_metrics(self, store):
        parent_id, client = store(make_comparison())

        metrics = _child(client, parent_id, "hybrid-bge").data.metrics
        assert metrics["recall_at_5"] == pytest.approx(1.0)
        assert metrics["latency_ms_mean"] == pytest.approx(90.0)

    def test_marks_an_interval_spanning_zero_as_inconclusive(self, store):
        # The delta is +0.5 but the interval is [-0.1, 1.0]. A leaderboard
        # sorted on delta alone would promote noise; this flag is the guard.
        parent_id, client = store(make_comparison())

        metrics = _child(client, parent_id, "hybrid-bge").data.metrics
        assert metrics["delta_recall_at_5"] == pytest.approx(0.5)
        assert metrics["delta_recall_at_5_conclusive"] == 0.0

    def test_marks_a_conclusive_interval(self, store):
        comparison = make_comparison()
        comparison.deltas["recall@5"]["hybrid-bge"]["ci_low"] = 0.2

        parent_id, client = store(comparison)

        metrics = _child(client, parent_id, "hybrid-bge").data.metrics
        assert metrics["delta_recall_at_5_conclusive"] == 1.0

    def test_tags_the_baseline(self, store):
        parent_id, client = store(make_comparison())

        assert _child(client, parent_id, "hybrid-pool-only").data.tags["is_baseline"] == "true"
        assert _child(client, parent_id, "hybrid-bge").data.tags["is_baseline"] == "false"

    def test_attaches_the_report_to_the_parent(self, store):
        parent_id, client = store(make_comparison())

        artifacts = {a.path for a in client.list_artifacts(parent_id)}
        assert {"comparison.md", "comparison.json"} <= artifacts

    def test_attaches_per_run_outcomes(self, store, tmp_path):
        parent_id, client = store(make_comparison())

        child = _child(client, parent_id, "hybrid-bge")
        assert [a.path for a in client.list_artifacts(child.info.run_id)] == ["run.json"]
        local = client.download_artifacts(child.info.run_id, "run.json", str(tmp_path))
        assert len(json.loads(open(local).read())["outcomes"]) == 2

    def test_warnings_travel_with_the_numbers(self, store):
        parent_id, client = store(make_comparison(warnings=["only 2 scored queries"]))

        assert "warnings.txt" in {a.path for a in client.list_artifacts(parent_id)}

    def test_no_warnings_file_when_there_are_none(self, store):
        parent_id, client = store(make_comparison())

        assert "warnings.txt" not in {a.path for a in client.list_artifacts(parent_id)}

    def test_drops_non_finite_metrics(self, store):
        comparison = make_comparison()
        comparison.runs[1].aggregate["mrr"] = float("nan")

        parent_id, client = store(comparison)

        # NaN means "not measured", which is not the same claim as zero.
        assert "mrr" not in _child(client, parent_id, "hybrid-bge").data.metrics


class TestFailureIsNotFatal:
    def test_an_unreachable_backend_returns_none_rather_than_raising(self, monkeypatch):
        # The reports are already on disk by this point; tracking must not be
        # able to turn a completed evaluation into a crash.
        # Without capping retries this one test spends four minutes in MLflow's
        # backoff before it gives up.
        monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
        monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "1")

        assert (
            log_comparison(make_comparison(), tracking_uri="http://127.0.0.1:1/nope")
            is None
        )


def _child(client, parent_id, name):
    experiment_id = client.get_run(parent_id).info.experiment_id
    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
    )
    return next(r for r in runs if r.info.run_name == name)
