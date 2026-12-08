"""HTTP-only evaluation CLI; use --suite all --mode all for every comparison."""

import argparse
import asyncio
import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import yaml
from pydantic import ValidationError

from evals.api import ApiClient, ApiError
from evals.cache import Cache
from evals.judge import JudgeResult, judge
from evals.memory_eval import run_memory
from evals.report import save_run, write_summary
from evals.settings import EvalSettings

_ROOT = Path(__file__).resolve().parents[1]
_DATASETS = _ROOT / "evals/datasets"
_RESULTS = _ROOT / "evals/results"
_MODELS = _ROOT / "config/models.yaml"
_MODES = {
    "routing": ("router", "always_cloud", "always_local"),
    "multiagent": ("team", "single_agent"),
    "memory": ("with_state", "no_state"),
}
_ROLES = ("backend", "frontend", "slides")
_SECTIONS = re.compile(r"<(backend|frontend|slides)>\s*(.*?)\s*</\1>", re.I | re.S)
type JudgeFn = Callable[[str, str, str], Awaitable[JudgeResult]]


def percentile(values: list[float], percent: float) -> float | None:
    """Compute a linearly interpolated percentile, returning None for no observations."""
    if not 0 <= percent <= 100:
        raise ValueError("Percentile must be between 0 and 100")
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * percent / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _average(values: list) -> float | None:
    usable = [
        value
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    ]
    return mean(usable) if usable else None


def usage_delta(before: dict, after: dict) -> dict:
    """Subtract usage snapshots without turning missing or decreasing values into zero cost."""
    result = {}
    for key in ("cost_usd", "tokens_in", "tokens_out"):
        values = (before.get(key), after.get(key))
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            for value in values
        ):
            raise ValueError("Usage response is missing a finite numeric counter")
        delta = values[1] - values[0]
        if delta < -1e-12:
            raise ValueError("Usage counters decreased during an evaluation case")
        result[key] = max(0, delta)
    return result


def evaluate_check(content: str, check: dict) -> bool:
    """Apply a dataset's contains-any, multiline count, or character-length rule."""
    match check.get("type"):
        case "contains_any":
            values = check.get("values")
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(v, str) and v for v in values)
            ):
                raise ValueError("contains_any requires nonempty string values")
            return any(value in content for value in values)
        case "min_count":
            count, pattern = check.get("count"), check.get("pattern")
            if (
                not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
                or not isinstance(pattern, str)
            ):
                raise ValueError("Invalid min_count rule")
            try:
                return len(re.findall(pattern, content, re.M)) >= count
            except re.error as exc:
                raise ValueError("Invalid artifact regex") from exc
        case "min_length":
            count = check.get("chars")
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError("Invalid min_length rule")
            return len(content) >= count
        case _:
            raise ValueError("Unknown artifact check type")


def check_artifacts(checks: dict, artifacts: list[dict]) -> dict:
    """Check combined artifact content separately for each of the three worker roles."""
    by_role = {}
    for role in _ROLES:
        content = "\n\n".join(
            item.get("content", "") for item in artifacts if item.get("role") == role
        )
        rules = checks.get(role, [])
        passed = [evaluate_check(content, rule) for rule in rules]
        by_role[role] = {"passed": bool(content and rules and all(passed)), "checks": passed}
    return {"success": all(value["passed"] for value in by_role.values()), "by_role": by_role}


async def poll_tasks(
    api: Any,
    project_id: int,
    *,
    timeout: float = 600.0,
    interval: float = 3.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[list[dict], bool]:
    """Poll until no task is pending, returning a timeout flag instead of hanging."""
    deadline = clock() + timeout
    while True:
        tasks = await api.list_tasks(project_id)
        if any(task.get("status") not in {"todo", "doing", "done", "failed"} for task in tasks):
            raise ValueError("Unexpected task status")
        if not any(task["status"] in {"todo", "doing"} for task in tasks):
            return tasks, False
        remaining = deadline - clock()
        if remaining <= 0:
            return tasks, True
        await sleep(min(interval, remaining))


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def _failure(exc: Exception) -> str:
    return f"API HTTP {exc.status}" if isinstance(exc, ApiError) else type(exc).__name__


@dataclass
class _Context:
    api: Any
    settings: EvalSettings
    models: dict
    cache: Cache
    judge_fn: JudgeFn
    clock: Callable[[], float]
    sleep: Callable[[float], Awaitable[None]]

    @property
    def config_hash(self) -> str:
        return _fingerprint(self.models)

    async def score(self, suite: str, mode: str, prompt: str, answer: str, reference: str) -> dict:
        cache_prompt = json.dumps([prompt, answer, reference], ensure_ascii=True)
        model = f"{self.settings.judge_provider}/{self.settings.judge_model}"
        cached = self.cache.get(suite + ":judge", mode, model, cache_prompt)
        grade, hit = None, False
        if cached is not None:
            try:
                candidate = JudgeResult.model_validate(cached)
                if candidate.score is not None and candidate.error is None:
                    grade, hit = candidate, True
            except ValidationError:
                pass
        if grade is None:
            try:
                grade = await self.judge_fn(prompt, answer, reference)
                if grade.score is None and not grade.error:
                    grade = JudgeResult(error="Judge omitted a score")
            except Exception as exc:
                grade = JudgeResult(error=f"Judge failed ({type(exc).__name__})")
            if grade.score is not None and grade.error is None:
                self.cache.put(suite + ":judge", mode, model, cache_prompt, grade.model_dump())
        return {
            "judge_score": grade.score,
            "judge_rationale": grade.rationale,
            "judge_error": grade.error,
            "judge_cache_hit": hit,
        }


def routing_model(mode: str, models: dict) -> str:
    """Resolve baseline identifiers from YAML instead of pinning provider model names."""
    if mode == "router":
        return "auto"
    entry = models["tiers"]["advanced"][0] if mode == "always_cloud" else models["local"]
    return f"{entry['provider']}/{entry['model']}"


async def _routing(context: _Context, mode: str, items: list[dict]) -> dict:
    requested = routing_model(mode, context.models)
    project_id, project_error = None, None
    records = []
    for item in items:
        row = {**item, "requested_model": requested, "cache_hit": False}
        try:
            cached = context.cache.get("routing:answer", mode, requested, item["prompt"])
            if cached is not None:
                required = ("latency_s", "cost_usd", "tokens_in", "tokens_out")
                valid = (
                    cached.get("model_config_hash") == context.config_hash
                    and cached.get("api_base_url") == context.settings.api_base_url
                    and isinstance(cached.get("response"), dict)
                    and isinstance(cached["response"].get("reply"), str)
                    and not cached["response"].get("blocked_by")
                    and all(
                        isinstance(cached["response"].get(key), str)
                        for key in ("provider", "model", "tier", "routed_reason")
                    )
                    and isinstance(cached.get("measured_at"), str)
                    and isinstance(cached.get("origin_project_id"), int)
                    and all(
                        isinstance(cached.get(key), (int, float))
                        and not isinstance(cached.get(key), bool)
                        and math.isfinite(cached[key])
                        and cached[key] >= 0
                        for key in required
                    )
                )
                if not valid:
                    cached = None
            if cached is None:
                if project_error:
                    raise ApiError(0, project_error)
                if project_id is None:
                    try:
                        project = await context.api.create_project(
                            f"Routing - {mode}", "Routing evaluation"
                        )
                        project_id = project["id"]
                    except Exception as exc:
                        project_error = _failure(exc)
                        raise
                before = await context.api.get_usage(project_id)
                start = context.clock()
                reply = await context.api.chat(project_id, "backend", item["prompt"], requested)
                elapsed = context.clock() - start
                if not isinstance(reply.get("reply"), str):
                    raise ValueError("Chat reply must contain text")
                if not reply.get("blocked_by") and any(
                    not isinstance(reply.get(key), str)
                    for key in ("provider", "model", "tier", "routed_reason")
                ):
                    raise ValueError("Routing response is missing metadata")
                after = await context.api.get_usage(project_id)
                cached = {
                    "response": reply,
                    "latency_s": elapsed,
                    **usage_delta(before, after),
                    "model_config_hash": context.config_hash,
                    "api_base_url": context.settings.api_base_url,
                    "origin_project_id": project_id,
                    "measured_at": datetime.now().astimezone().isoformat(),
                }
                if reply.get("provider") and reply.get("model") and not reply.get("blocked_by"):
                    context.cache.put("routing:answer", mode, requested, item["prompt"], cached)
            else:
                row["cache_hit"] = True
            reply = cached["response"]
            answer = reply.get("reply", "")
            if not isinstance(answer, str):
                raise ValueError("Chat reply must contain text")
            row.update(
                {key: cached[key] for key in ("latency_s", "cost_usd", "tokens_in", "tokens_out")}
            )
            row.update(
                {
                    key: reply.get(key)
                    for key in ("provider", "model", "tier", "routed_reason", "blocked_by")
                }
            )
            row.update(
                answer=answer,
                status="completed",
                measured_at=cached["measured_at"],
                origin_project_id=cached["origin_project_id"],
                actual_spent_usd=0.0 if row["cache_hit"] else row["cost_usd"],
            )
            row.update(
                await context.score("routing", mode, item["prompt"], answer, item["reference"])
            )
        except Exception as exc:
            row.update(status="error", error=_failure(exc))
        records.append(row)
    pii = [row for row in records if row["has_pii"]]
    latencies = [row["latency_s"] for row in records if "latency_s" in row]
    metrics = {
        "mean_cost_usd": _average([row.get("cost_usd") for row in records]),
        "mean_judge_score": _average([row.get("judge_score") for row in records]),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "pii_local_pct": 100 * sum(row.get("provider") == "ollama" for row in pii) / len(pii)
        if pii
        else None,
        "tier_accuracy_pct": 100
        * sum(row.get("tier") == row["expected_tier"] for row in records)
        / len(records)
        if mode == "router" and records
        else None,
        "baseline_model_match_pct": 100
        * sum(f"{row.get('provider')}/{row.get('model')}" == requested for row in records)
        / len(records)
        if mode != "router" and records
        else None,
        "mean_tokens_in": _average([row.get("tokens_in") for row in records]),
        "mean_tokens_out": _average([row.get("tokens_out") for row in records]),
        "actual_spend_usd": (
            sum(row.get("actual_spent_usd", 0) for row in records)
            if all(row["status"] == "completed" for row in records)
            else None
        ),
        "blocked_count": sum(bool(row.get("blocked_by")) for row in records),
        "error_count": sum(row["status"] == "error" for row in records),
        "judge_error_count": sum(bool(row.get("judge_error")) for row in records),
        "judge_sample_count": sum(row.get("judge_score") is not None for row in records),
        "cache_hits": sum(row["cache_hit"] for row in records),
        "judge_cache_hits": sum(bool(row.get("judge_cache_hit")) for row in records),
    }
    return {
        "project_id": project_id,
        "requested_model": requested,
        "records": records,
        "metrics": metrics,
        "notes": [],
    }


async def _multiagent(context: _Context, mode: str, items: list[dict]) -> dict:
    records = []
    for item in items:
        row = {"id": item["id"], "request": item["request"], "success": False}
        try:
            project = await context.api.create_project(
                f"Project evaluation - {item['id']}", item["request"]
            )
            project_id = project["id"]
            before = await context.api.get_usage(project_id)
            start = context.clock()
            prompt = item["request"]
            if mode == "single_agent":
                prompt = (
                    "Complete every part yourself as a single developer. "
                    "Return complete work in three sections: <backend>...</backend>, "
                    "<frontend>...</frontend>, <slides>...</slides>.\n\n" + prompt
                )
            reply = await context.api.chat(
                project_id, "lead" if mode == "team" else "backend", prompt, "auto"
            )
            tasks, timed_out = await poll_tasks(
                context.api, project_id, clock=context.clock, sleep=context.sleep
            )
            if mode == "team":
                artifacts = await context.api.list_artifacts(project_id)
            else:
                sections = {role: [] for role in _ROLES}
                for match in _SECTIONS.finditer(reply.get("reply", "")):
                    sections[match[1].lower()].append(match[2])
                artifacts = [
                    {"role": role, "content": "\n\n".join(parts)}
                    for role, parts in sections.items()
                ]
            wall_time = context.clock() - start
            after = await context.api.get_usage(project_id)
            checked = check_artifacts(item["checks"], artifacts)
            answer = "\n\n".join(
                f"## {role.title()}\n"
                + "\n".join(
                    artifact.get("content", "")
                    for artifact in artifacts
                    if artifact.get("role") == role
                )
                for role in _ROLES
            )
            row.update(
                project_id=project_id,
                status="completed",
                timed_out=timed_out,
                wall_time_s=wall_time,
                artifacts=artifacts,
                tasks=tasks,
                evaluation_source="artifacts" if mode == "team" else "reply_sections",
                checks=checked,
                blocked_by=reply.get("blocked_by"),
                success=checked["success"] and not timed_out and not reply.get("blocked_by"),
                **usage_delta(before, after),
            )
            row.update(
                await context.score(
                    "multiagent", mode, item["request"], answer, json.dumps(item["checks"])
                )
            )
        except Exception as exc:
            row.update(status="error", error=_failure(exc))
        records.append(row)
    return {
        "records": records,
        "notes": [],
        "metrics": {
            "task_success_rate_pct": 100
            * sum(bool(row["success"]) for row in records)
            / len(records)
            if records
            else None,
            "mean_judge_score": _average([row.get("judge_score") for row in records]),
            "mean_cost_usd": _average([row.get("cost_usd") for row in records]),
            "mean_tokens_in": _average([row.get("tokens_in") for row in records]),
            "mean_tokens_out": _average([row.get("tokens_out") for row in records]),
            "mean_wall_time_s": _average([row.get("wall_time_s") for row in records]),
            "error_count": sum(
                row["status"] == "error" or row.get("timed_out", False) for row in records
            ),
            "judge_error_count": sum(bool(row.get("judge_error")) for row in records),
            "judge_cache_hits": sum(bool(row.get("judge_cache_hit")) for row in records),
        },
    }


def _dataset(suite: str, directory: Path, limit: int | None) -> list[dict]:
    name = {
        "routing": "routing.jsonl",
        "multiagent": "projects.jsonl",
        "memory": "memory_facts.json",
    }[suite]
    text = (directory / name).read_text(encoding="utf-8")
    items = (
        json.loads(text)
        if name.endswith(".json")
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    if (
        not isinstance(items, list)
        or not items
        or not all(isinstance(item, dict) and isinstance(item.get("id"), str) for item in items)
    ):
        raise ValueError("Dataset must contain identified objects")
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("Dataset IDs must be unique")
    for item in items:
        if suite == "routing":
            if (
                not isinstance(item.get("prompt"), str)
                or not item["prompt"]
                or item.get("expected_tier") not in {"simple", "common", "advanced"}
                or not isinstance(item.get("has_pii"), bool)
                or not isinstance(item.get("reference"), str)
            ):
                raise ValueError("Invalid routing dataset row")
        elif suite == "multiagent":
            if (
                not isinstance(item.get("request"), str)
                or not item["request"]
                or set(item.get("checks", {})) != set(_ROLES)
            ):
                raise ValueError("Invalid project dataset row")
            for rules in item["checks"].values():
                if not rules:
                    raise ValueError("Each project role needs checks")
                for rule in rules:
                    evaluate_check("", rule)
        elif (
            item.get("kind") not in {"task", "decision", "artifact"}
            or not isinstance(item.get("data"), dict)
            or not item.get("question")
            or not item.get("expected")
            or item.get("agent", "backend") not in _ROLES
        ):
            raise ValueError("Invalid memory dataset row")
    return items[:limit] if limit is not None else items


def _pairs(suite: str, mode: str) -> list[tuple[str, str]]:
    suites = list(_MODES) if suite == "all" else [suite]
    if suite not in {*_MODES, "all"}:
        raise ValueError("Unknown suite")
    if suite == "all" and mode != "all":
        raise ValueError("Use --mode all with --suite all, or select an individual suite")
    pairs = []
    for selected in suites:
        modes = _MODES[selected] if mode == "all" else (mode,)
        if any(value not in _MODES[selected] for value in modes):
            raise ValueError(f"Invalid mode for {selected}")
        pairs.extend((selected, value) for value in modes)
    return pairs


def run_benchmark(
    suite: str,
    mode: str,
    runs: int,
    limit: int | None = None,
    *,
    no_cache: bool = False,
    no_prompt: bool = False,
    settings: EvalSettings | None = None,
    api: Any = None,
    judge_fn: JudgeFn | None = None,
    datasets_dir: Path = _DATASETS,
    results_dir: Path = _RESULTS,
    models_path: Path = _MODELS,
    cache_dir: Path | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    input_fn: Callable[[str], str] = input,
) -> list[Path]:
    """Run selected suites with injectable boundaries and save date-scoped JSON plus Markdown."""
    if isinstance(runs, bool) or not isinstance(runs, int) or runs <= 0:
        raise ValueError("runs must be a positive integer")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError("limit must be a positive integer")
    pairs = _pairs(suite, mode)
    config = settings or EvalSettings()
    models = yaml.safe_load(Path(models_path).read_text(encoding="utf-8"))
    # Validate both baseline references before any HTTP or judge calls.
    routing_model("always_cloud", models)
    routing_model("always_local", models)
    datasets = {selected: _dataset(selected, Path(datasets_dir), limit) for selected, _ in pairs}
    cache = (
        Cache(cache_dir, enabled=not no_cache)
        if cache_dir is not None
        else Cache(enabled=not no_cache)
    )
    date = datetime.now().astimezone().date().isoformat()
    directory = Path(results_dir) / date

    async def execute() -> list[Path]:
        client = api if api is not None else ApiClient(config.api_base_url)

        async def configured_judge(prompt: str, answer: str, reference: str) -> JudgeResult:
            return await judge(prompt, answer, reference, settings=config)

        context = _Context(
            client, config, models, cache, judge_fn or configured_judge, clock, sleep
        )
        paths = []
        try:
            for _ in range(runs):
                for selected, selected_mode in pairs:
                    items = datasets[selected]
                    common = {
                        "schema_version": 1,
                        "suite": selected,
                        "mode": selected_mode,
                        "date": date,
                        "started_at": datetime.now().astimezone().isoformat(),
                        "sample_size": len(items),
                        "dataset_hash": _fingerprint(items),
                        "model_config_hash": context.config_hash,
                        "judge_model": f"{config.judge_provider}/{config.judge_model}",
                        "api_base_url": config.api_base_url,
                        "cache_enabled": not no_cache,
                    }
                    try:
                        if selected == "routing":
                            result = await _routing(context, selected_mode, items)
                        elif selected == "multiagent":
                            result = await _multiagent(context, selected_mode, items)
                        else:
                            result = await run_memory(
                                client, selected_mode, items, no_prompt=no_prompt, input_fn=input_fn
                            )
                    except Exception as exc:
                        result = {
                            "records": [],
                            "notes": [f"Suite could not complete: {_failure(exc)}"],
                            "metrics": {"error_count": len(items)},
                        }
                    errors = result["metrics"].get("error_count", 0) + result["metrics"].get(
                        "judge_error_count", 0
                    )
                    status = "completed_with_errors" if errors else "completed"
                    if (
                        selected == "memory"
                        and not errors
                        and result["metrics"].get("asked_count", 0) == 0
                    ):
                        status = "skipped"
                    paths.append(save_run({**common, **result, "status": status}, directory))
        finally:
            if api is None:
                await client.close()
        write_summary(directory)
        return paths

    return asyncio.run(execute())


def main(argv: list[str] | None = None) -> int:
    """Parse the evaluation CLI, write all requested results, and report infrastructure failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=[*_MODES, "all"], required=True)
    parser.add_argument("--mode", required=True, help="Suite mode, or all for every mode/baseline")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--no-cache", action="store_true", help="Bypass reads/writes for independent measurements"
    )
    parser.add_argument(
        "--no-prompt", action="store_true", help="Do not wait for memory restart confirmation"
    )
    args = parser.parse_args(argv)
    try:
        paths = run_benchmark(
            args.suite,
            args.mode,
            args.runs,
            args.limit,
            no_cache=args.no_cache,
            no_prompt=args.no_prompt,
        )
    except ValidationError:
        print("Invalid evaluation settings or configuration.", file=sys.stderr)
        return 1
    except (ValueError, OSError, ApiError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    failed = False
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        print(f"{result['status']}: {path}")
        failed |= result["status"] == "completed_with_errors"
    if paths:
        print(f"Summary: {paths[0].parent / 'summary.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
