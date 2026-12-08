"""Save run records and summarize date-scoped results with sample standard deviations."""

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

_COLUMNS = {
    "routing": [
        ("mean_cost_usd", "USD/query"),
        ("mean_judge_score", "Score"),
        ("latency_p50_s", "p50 (s)"),
        ("latency_p95_s", "p95 (s)"),
        ("pii_local_pct", "PII local %"),
        ("tier_accuracy_pct", "Tier accuracy %"),
        ("error_count", "Errors"),
        ("judge_error_count", "Judge errors"),
        ("cache_hits", "Cache hits"),
    ],
    "multiagent": [
        ("task_success_rate_pct", "Success %"),
        ("mean_judge_score", "Score"),
        ("mean_cost_usd", "USD/session"),
        ("mean_tokens_in", "Tokens in"),
        ("mean_tokens_out", "Tokens out"),
        ("mean_wall_time_s", "Wall time (s)"),
        ("error_count", "Errors"),
        ("judge_error_count", "Judge errors"),
    ],
    "memory": [
        ("recall_pct", "Recall %"),
        ("asked_count", "Asked"),
        ("seeded_count", "Seeded"),
        ("skipped_count", "Skipped"),
        ("error_count", "Errors"),
    ],
}


def aggregate_runs(runs: list[dict]) -> dict:
    """Aggregate each metric across run values with arithmetic mean and sample std."""
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for run in runs:
        grouped[(run["suite"], run["mode"])].append(run)
    result: dict[str, dict] = {}
    for (suite, mode), group in sorted(grouped.items()):
        metrics = {}
        names = {name for run in group for name in run.get("metrics", {})}
        for name in sorted(names):
            values = [run.get("metrics", {}).get(name) for run in group]
            numbers = [
                float(value)
                for value in values
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ]
            metrics[name] = {
                "mean": mean(numbers) if numbers else None,
                "std": stdev(numbers) if len(numbers) > 1 else None,
                "n": len(numbers),
            }
        result.setdefault(suite, {})[mode] = {
            "runs": len(group),
            "samples": sum(run.get("sample_size", 0) for run in group),
            "metrics": metrics,
        }
    return result


def _number(value: dict | None) -> str:
    if value is None or value["mean"] is None:
        return "n/a"
    deviation = f"{value['std']:.4f}" if value["std"] is not None else "n/a"
    return f"{value['mean']:.4f} \u00b1 {deviation}"


def routing_comparison(runs: list[dict]) -> dict[str, Any]:
    """Compare complete, compatible router/cloud samples without dividing by zero."""
    routing = [
        run
        for run in runs
        if run.get("suite") == "routing" and run.get("mode") in {"router", "always_cloud"}
    ]
    groups = aggregate_runs(routing).get("routing", {})
    result: dict[str, Any] = {
        "cost_reduction_pct": None,
        "score_drop_pct": None,
        "cost_target_met": None,
        "score_target_met": None,
        "pii_target_met": None,
        "reason": None,
    }
    if not all(mode in groups for mode in ("router", "always_cloud")):
        result["reason"] = "Both router and always_cloud runs are needed."
        return result
    for key in ("dataset_hash", "model_config_hash", "judge_model", "api_base_url"):
        if len({json.dumps(run.get(key), sort_keys=True) for run in routing}) > 1:
            result["reason"] = "Mixed datasets, model configs, or judges are not comparable."
            return result
    if any(
        run.get("metrics", {}).get(key, 0)
        for run in routing
        for key in ("error_count", "judge_error_count", "blocked_count")
    ):
        result["reason"] = (
            "API failures, judge failures, or blocked answers make the comparison incomplete."
        )
        return result

    def metric(mode: str, key: str) -> float | None:
        return groups[mode]["metrics"].get(key, {}).get("mean")

    cloud_cost, router_cost = (
        metric("always_cloud", "mean_cost_usd"),
        metric("router", "mean_cost_usd"),
    )
    cloud_score, router_score = (
        metric("always_cloud", "mean_judge_score"),
        metric("router", "mean_judge_score"),
    )
    if cloud_cost is not None and cloud_cost > 0 and router_cost is not None:
        result["cost_reduction_pct"] = 100 * (cloud_cost - router_cost) / cloud_cost
        result["cost_target_met"] = result["cost_reduction_pct"] >= 40 or math.isclose(
            result["cost_reduction_pct"], 40, rel_tol=0, abs_tol=1e-9
        )
    if cloud_score is not None and cloud_score > 0 and router_score is not None:
        result["score_drop_pct"] = 100 * (cloud_score - router_score) / cloud_score
        result["score_target_met"] = result["score_drop_pct"] <= 5 or math.isclose(
            result["score_drop_pct"], 5, rel_tol=0, abs_tol=1e-9
        )
    pii = metric("router", "pii_local_pct")
    if pii is not None:
        result["pii_target_met"] = pii == 100
    return result


def render_summary(runs: list[dict], date: str, *, warnings: list[str] | None = None) -> str:
    """Render one table per suite, sample counts, comparisons, and measurement notes."""
    groups = aggregate_runs(runs)
    lines = [
        f"# RouteChat evaluation - {date}",
        "",
        "Metrics are mean \u00b1 sample standard deviation across runs; one run has std n/a.",
        "Samples include attempted cases; asked/skipped/error counts show usable coverage.",
        "",
    ]
    for suite, columns in _COLUMNS.items():
        if suite not in groups:
            continue
        lines += [
            f"## {suite.title()}",
            "",
            "| Mode | Runs | Samples | " + " | ".join(label for _, label in columns) + " |",
            "|---|---:|---:|" + "---:|" * len(columns),
        ]
        for mode, group in sorted(groups[suite].items()):
            values = [_number(group["metrics"].get(key)) for key, _ in columns]
            lines.append(
                f"| {mode} | {group['runs']} | {group['samples']} | " + " | ".join(values) + " |"
            )
        lines.append("")
    if "routing" in groups:
        comparison = routing_comparison(runs)
        lines += ["## Routing targets", ""]
        if comparison["reason"]:
            lines.append(comparison["reason"])
        for label, key in (
            ("Cost reduction (target >=40%)", "cost_reduction_pct"),
            ("Judge score drop (target <=5%)", "score_drop_pct"),
        ):
            value = comparison[key]
            lines.append(f"- {label}: " + (f"{value:.2f}%" if value is not None else "n/a"))
        for label, key in (
            ("Cost target", "cost_target_met"),
            ("Score target", "score_target_met"),
            ("100% PII local target", "pii_target_met"),
        ):
            value = comparison[key]
            lines.append(
                f"- {label}: " + ("n/a" if value is None else "met" if value else "not met")
            )
        lines.append("")
    lines += [
        "## Measurement notes",
        "",
        "- Cost/tokens use RouteChat usage deltas and exclude direct judge billing.",
        "- Cached answers reuse their original cost/latency; actual spend is recorded separately.",
        "- Cache hits are not independent repetitions. Use --no-cache for fresh timing and std.",
        "- Requested baseline models remain subject to server PII, availability, and budget rules.",
        "- Memory seed steps without public write endpoints are skipped, never fabricated.",
        "",
    ]
    notes = sorted({note for run in runs for note in run.get("notes", [])} | set(warnings or []))
    lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines).rstrip() + "\n"


def save_run(result: dict, directory: Path) -> Path:
    """Save the next available run number without overwriting an earlier experiment."""
    directory.mkdir(parents=True, exist_ok=True)
    suite, mode = result["suite"], result["mode"]
    if not re.fullmatch(r"[a-z_]+", suite) or not re.fullmatch(r"[a-z_]+", mode):
        raise ValueError("Invalid suite or mode name")
    number = 1
    while True:
        path = directory / f"{suite}-{mode}-run{number}.json"
        try:
            with path.open("x", encoding="utf-8") as file:
                json.dump(
                    {**result, "run": number}, file, indent=2, ensure_ascii=True, allow_nan=False
                )
                file.write("\n")
            return path
        except FileExistsError:
            number += 1


def write_summary(directory: Path) -> Path:
    """Aggregate all valid run files in one date directory and write summary.md."""
    runs, warnings = [], []
    for path in sorted(directory.glob("*-run*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or value.get("suite") not in _COLUMNS:
                raise ValueError("Invalid run schema")
            if not isinstance(value.get("metrics"), dict) or not isinstance(value.get("mode"), str):
                raise ValueError("Invalid run metrics")
            runs.append(value)
        except (OSError, ValueError):
            warnings.append(f"Skipped unreadable or invalid run file: {path.name}")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "summary.md"
    path.write_text(render_summary(runs, directory.name, warnings=warnings), encoding="utf-8")
    return path
