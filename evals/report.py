"""Rendering run and comparison results as JSON and markdown."""

import json
import math
from pathlib import Path

from evals.schema import ComparisonResult, RunResult

DEFAULT_REPORT_DIR = Path("evals/results")
TABLE_METRICS = (
    "recall@5",
    "precision@5",
    "ndcg@5",
    "mrr",
    "hit_rate@5",
    "recall@10",
)


def _fmt(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.3f}"


def save_json(result, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def render_runs_table(runs: list[RunResult]) -> str:
    header = "| config | " + " | ".join(TABLE_METRICS) + " | latency ms |"
    divider = "|---" * (len(TABLE_METRICS) + 2) + "|"
    rows = [
        "| "
        + run.config_name
        + " | "
        + " | ".join(_fmt(run.aggregate.get(m)) for m in TABLE_METRICS)
        + f" | {run.aggregate.get('latency_ms_mean', 0):.0f} |"
        for run in runs
    ]
    return "\n".join([header, divider, *rows])


def render_comparison(comparison: ComparisonResult) -> str:
    lines = [
        "# Retrieval evaluation",
        "",
        f"Baseline: `{comparison.baseline}`  ",
        f"Dataset fingerprint: `{comparison.dataset_fingerprint}`  ",
        f"Queries scored: {comparison.runs[0].n_scored if comparison.runs else 0}",
        "",
    ]

    if comparison.warnings:
        lines.append("> **Read the numbers with this in mind**")
        lines.extend(f"> - {w}" for w in comparison.warnings)
        lines.append("")

    lines += ["## Results", "", render_runs_table(comparison.runs), ""]

    if any(comparison.deltas.values()):
        lines += [
            "## Change versus baseline",
            "",
            "Per-query paired comparison. `wins/losses` counts queries where the "
            "variant scored higher or lower than the baseline; the interval is a "
            "95% bootstrap on the mean difference. An interval spanning zero means "
            "the difference is not distinguishable from noise.",
            "",
            "| metric | config | delta | wins | losses | ties | 95% interval |",
            "|---|---|---|---|---|---|---|",
        ]
        for metric, variants in comparison.deltas.items():
            for name, stats in variants.items():
                spans_zero = stats["ci_low"] <= 0 <= stats["ci_high"]
                interval = (
                    f"[{stats['ci_low']:+.3f}, {stats['ci_high']:+.3f}]"
                    + (" (inconclusive)" if spans_zero else "")
                )
                lines.append(
                    f"| {metric} | {name} | {stats['mean_delta']:+.3f} | "
                    f"{stats['wins']:.0f} | {stats['losses']:.0f} | "
                    f"{stats['ties']:.0f} | {interval} |"
                )
        lines.append("")

    notes = {note for run in comparison.runs for note in run.notes}
    if notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in sorted(notes)] + [""]

    return "\n".join(lines)


def save_markdown(comparison: ComparisonResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_comparison(comparison), encoding="utf-8")
    return path
