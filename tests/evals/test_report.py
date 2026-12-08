"""Run aggregation, exact target boundaries, and durable date-scoped reporting."""

import json
import math
from pathlib import Path

import pytest

from evals.report import aggregate_runs, render_summary, routing_comparison, save_run, write_summary


def _run(mode: str, metrics: dict, *, suite: str = "routing", samples: int = 2) -> dict:
    return {
        "suite": suite,
        "mode": mode,
        "sample_size": samples,
        "metrics": metrics,
        "dataset_hash": "fixture-data",
        "model_config_hash": "fixture-config",
        "judge_model": "fixture/judge",
        "api_base_url": "http://fixture-api",
    }


def test_mean_sample_std_and_sample_size() -> None:
    """Compute std across run values, keep zeros, and count missing measurements separately."""
    result = aggregate_runs(
        [
            _run("router", {"cost": 2, "zero": 0, "missing": None}),
            _run("router", {"cost": 4, "zero": 0, "missing": 8}),
        ]
    )["routing"]["router"]
    assert result["runs"] == 2 and result["samples"] == 4
    assert result["metrics"]["cost"] == {"mean": 3, "std": pytest.approx(math.sqrt(2)), "n": 2}
    assert result["metrics"]["zero"] == {"mean": 0, "std": 0, "n": 2}
    assert result["metrics"]["missing"] == {"mean": 8, "std": None, "n": 1}


def test_one_run_std_is_na() -> None:
    """Show n/a for one-run std rather than implying observed zero variance."""
    text = render_summary([_run("router", {"mean_cost_usd": 0.2})], "2030-01-02")
    assert "2030-01-02" in text
    assert "0.2000 \u00b1 n/a" in text
    assert "| Mode | Runs | Samples |" in text


def test_target_boundaries() -> None:
    """Treat exactly 40% lower cost and exactly 5% lower score as meeting the targets."""
    comparison = routing_comparison(
        [
            _run("router", {"mean_cost_usd": 0.06, "mean_judge_score": 7.6, "pii_local_pct": 100}),
            _run("always_cloud", {"mean_cost_usd": 0.1, "mean_judge_score": 8}),
        ]
    )
    assert comparison["cost_reduction_pct"] == pytest.approx(40)
    assert comparison["score_drop_pct"] == pytest.approx(5)
    assert comparison["cost_target_met"] is True
    assert comparison["score_target_met"] is True
    assert comparison["pii_target_met"] is True


def test_missing_baseline_and_zero_denominators() -> None:
    """Do not divide by zero or turn absent comparisons into target passes."""
    assert routing_comparison([_run("router", {})])["reason"]
    comparison = routing_comparison(
        [
            _run("router", {"mean_cost_usd": 0, "mean_judge_score": 0, "pii_local_pct": None}),
            _run("always_cloud", {"mean_cost_usd": 0, "mean_judge_score": 0}),
        ]
    )
    assert comparison["cost_reduction_pct"] is None
    assert comparison["score_drop_pct"] is None
    assert comparison["pii_target_met"] is None


@pytest.mark.parametrize(
    "field", ["dataset_hash", "model_config_hash", "judge_model", "api_base_url"]
)
def test_incompatible_experiments_are_not_compared(field: str) -> None:
    """Require the same prompt set, model config, judge, and API deployment."""
    router = _run("router", {"mean_cost_usd": 1})
    cloud = _run("always_cloud", {"mean_cost_usd": 2})
    cloud[field] = "different-fixture"
    comparison = routing_comparison([router, cloud])
    assert comparison["reason"]
    assert comparison["cost_target_met"] is None


@pytest.mark.parametrize("error_field", ["error_count", "judge_error_count", "blocked_count"])
def test_incomplete_runs_cannot_claim_targets(error_field: str) -> None:
    """Do not declare a cost win when errors or blocks removed useful answers."""
    comparison = routing_comparison(
        [
            _run("router", {"mean_cost_usd": 0.01, error_field: 1}),
            _run("always_cloud", {"mean_cost_usd": 1}),
        ]
    )
    assert comparison["reason"]
    assert comparison["cost_target_met"] is None


def test_one_table_per_suite_and_measurement_notes() -> None:
    """Keep suites separate and disclose cache reuse and skipped memory seeds."""
    text = render_summary(
        [
            _run("router", {"mean_cost_usd": 0.1}),
            _run("team", {"task_success_rate_pct": 50}, suite="multiagent"),
            _run("with_state", {"recall_pct": None, "skipped_count": 10}, suite="memory"),
        ],
        "2030-01-02",
    )
    for suite in ("Routing", "Multiagent", "Memory"):
        assert f"## {suite}" in text
    assert text.count("| Mode | Runs | Samples |") == 3
    assert "not independent repetitions" in text
    assert "write endpoints" in text
    assert "n/a" in text


def test_write_summary_aggregates_all_runs_without_overwriting(tmp_path: Path) -> None:
    """Append run numbers and include earlier runs plus malformed-file diagnostics."""
    directory = tmp_path / "2030-01-02"
    first = save_run(_run("router", {"mean_cost_usd": 0.1}), directory)
    original = first.read_text()
    second = save_run(_run("router", {"mean_cost_usd": 0.3}), directory)
    assert first.name == "routing-router-run1.json"
    assert second.name == "routing-router-run2.json"
    assert first.read_text() == original
    assert json.loads(second.read_text())["run"] == 2
    (directory / "routing-router-run3.json").write_text("invalid JSON")
    summary = write_summary(directory).read_text()
    assert "0.2000" in summary
    assert "| router | 2 | 4 |" in summary
    assert "routing-router-run3.json" in summary


@pytest.mark.parametrize(
    ("suite", "mode"), [("../outside", "router"), ("routing", "../../outside")]
)
def test_result_names_cannot_escape_directory(tmp_path: Path, suite: str, mode: str) -> None:
    """Reject unsafe output name components before opening a result file."""
    with pytest.raises(ValueError):
        save_run(_run(mode, {}, suite=suite), tmp_path)
