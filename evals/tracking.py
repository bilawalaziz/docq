"""Optional MLflow tracking for retrieval evaluation runs.

The harness already produces exactly what an experiment tracker wants: a
configuration (params), an aggregate (metrics) and a report (artifacts). This
is a wrapper around that output rather than a second code path — nothing here
can change what a run scores, and a tracking failure never fails an evaluation
that has already been computed and written to disk.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import TYPE_CHECKING

from app.core.logging import get_logger
from evals.report import render_comparison
from evals.schema import SCHEMA_VERSION, ComparisonResult, RunResult

if TYPE_CHECKING:
    from evals.configs import RetrievalConfig

# evals.configs is deliberately not imported at module scope: it reaches
# app.services.retrieval, which loads the embedding model at import time. This
# module is imported to build the CLI parser, which must stay cheap.

logger = get_logger(__name__)

DEFAULT_EXPERIMENT = "docq-retrieval"
# MLflow 3 put the filesystem backend ("./mlruns") into maintenance mode and
# raises unless MLFLOW_ALLOW_FILE_STORE is set, so the zero-configuration local
# default has to be sqlite.
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"

INSTALL_HINT = (
    "MLflow tracking requires the optional 'tracking' extra: "
    "uv sync --extra tracking"
)

# MLflow accepts alphanumerics, underscore, dash, period, space and slash.
_INVALID_NAME_CHARS = re.compile(r"[^\w./ -]")


def metric_name(name: str) -> str:
    """Make a metric name loggable.

    MLflow rejects `@`, which every ranking metric here uses, so `recall@5`
    would fail the whole log call rather than that one metric.
    """
    return _INVALID_NAME_CHARS.sub("_", name.replace("@", "_at_"))


def ensure_available() -> None:
    """Raise before a long run starts if the extra is not installed."""
    try:
        import mlflow  # noqa: F401
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc


def _loggable(values: dict[str, float]) -> dict[str, float]:
    """Drop non-finite values; a metric that is NaN is absent, not zero."""
    return {
        metric_name(k): float(v)
        for k, v in values.items()
        if isinstance(v, (int, float)) and math.isfinite(v)
    }


def _params_for(config: RetrievalConfig) -> dict[str, str]:
    params: dict[str, object] = {
        "retriever": config.retriever,
        "reranker": config.reranker or "none",
        "query_transform": config.query_transform or "none",
        "top_k": config.top_k,
        "candidate_multiplier": config.candidate_multiplier,
    }
    if config.retriever_kwargs:
        params["retriever_kwargs"] = json.dumps(config.retriever_kwargs, sort_keys=True)
    return {k: str(v) for k, v in params.items()}


def _delta_metrics(comparison: ComparisonResult, config_name: str) -> dict[str, float]:
    """Per-query deltas against the baseline, with their intervals.

    The interval is logged alongside the delta because a tracking UI sorted on
    mean delta alone will happily rank noise. `_conclusive` is 0 when the 95%
    interval spans zero, which is the same caveat the markdown report prints.
    """
    out: dict[str, float] = {}
    for metric, variants in comparison.deltas.items():
        stats = variants.get(config_name)
        if not stats:
            continue
        base = f"delta_{metric_name(metric)}"
        out[base] = stats["mean_delta"]
        out[f"{base}_ci_low"] = stats["ci_low"]
        out[f"{base}_ci_high"] = stats["ci_high"]
        out[f"{base}_conclusive"] = (
            0.0 if stats["ci_low"] <= 0 <= stats["ci_high"] else 1.0
        )
    return out


def _log_run(mlflow, run: RunResult, comparison: ComparisonResult, config) -> None:
    if config is not None:
        mlflow.log_params(_params_for(config))
    mlflow.log_params(
        {
            "dataset_fingerprint": run.dataset_fingerprint,
            "corpus_chunks": str(run.corpus_fingerprint.n_chunks),
            "corpus_documents": str(run.corpus_fingerprint.n_documents),
        }
    )
    mlflow.set_tags(
        {
            "is_baseline": str(run.config_name == comparison.baseline).lower(),
            "queries_scored": str(run.n_scored),
            "schema_version": str(SCHEMA_VERSION),
        }
    )
    mlflow.log_metrics(
        _loggable(run.aggregate) | _loggable(_delta_metrics(comparison, run.config_name))
    )
    mlflow.log_text(
        json.dumps(run.model_dump(), indent=2, ensure_ascii=False), "run.json"
    )


def log_comparison(
    comparison: ComparisonResult,
    configs: list[RetrievalConfig] | None = None,
    experiment: str = DEFAULT_EXPERIMENT,
    tracking_uri: str | None = None,
) -> str | None:
    """Log a comparison as one parent run with a nested run per configuration.

    Returns the parent run id, or None if tracking failed. Failure is warned
    about and swallowed: the reports on disk are the authoritative output.
    """
    try:
        return _log_comparison(comparison, configs, experiment, tracking_uri)
    except Exception as exc:
        logger.warning(
            "mlflow tracking failed; the evaluation results are unaffected",
            error=str(exc),
        )
        return None


def _log_comparison(
    comparison: ComparisonResult,
    configs: list[RetrievalConfig] | None,
    experiment: str,
    tracking_uri: str | None,
) -> str:
    import mlflow

    from evals.configs import REGISTRY

    # An explicit --tracking-uri wins; otherwise MLFLOW_TRACKING_URI is left for
    # mlflow to read itself, and only a machine with neither gets the default —
    # mlflow's own fallback is the file store, which now raises.
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    elif not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(DEFAULT_TRACKING_URI)

    mlflow.set_experiment(experiment)
    by_name = {c.name: c for c in (configs or [])}

    parent_name = f"comparison-{len(comparison.runs)}-configs"
    with mlflow.start_run(run_name=parent_name) as parent:
        mlflow.set_tags(
            {
                "baseline": comparison.baseline,
                "dataset_fingerprint": comparison.dataset_fingerprint,
                "schema_version": str(SCHEMA_VERSION),
                "configs": ",".join(r.config_name for r in comparison.runs),
            }
        )
        mlflow.log_text(render_comparison(comparison), "comparison.md")
        mlflow.log_text(
            json.dumps(comparison.model_dump(), indent=2, ensure_ascii=False),
            "comparison.json",
        )
        # The warnings are what stops a reader over-trusting the numbers, so
        # they travel with them rather than living only in the terminal.
        if comparison.warnings:
            mlflow.log_text("\n".join(comparison.warnings), "warnings.txt")

        for run in comparison.runs:
            config = by_name.get(run.config_name) or REGISTRY.get(run.config_name)
            with mlflow.start_run(run_name=run.config_name, nested=True):
                _log_run(mlflow, run, comparison, config)

        logger.info(
            "comparison logged to mlflow",
            experiment=experiment,
            run_id=parent.info.run_id,
            configs=len(comparison.runs),
        )
        return parent.info.run_id
