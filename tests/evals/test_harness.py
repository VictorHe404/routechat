"""Fake-API evaluation runs, cache behavior, datasets, and HTTP/CLI boundaries."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import respx
import yaml

from evals import harness
from evals.api import ApiClient, ApiError
from evals.cache import Cache, cache_key
from evals.harness import (
    check_artifacts,
    evaluate_check,
    percentile,
    poll_tasks,
    run_benchmark,
    usage_delta,
)
from evals.judge import JudgeResult
from evals.memory_eval import run_memory, seed
from evals.settings import EvalSettings


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _Api:
    def __init__(self, models: dict, clock: _Clock, routing: list[dict]) -> None:
        self.models, self.clock = models, clock
        self.routing = {row["prompt"]: row for row in routing}
        self.projects = []
        self.calls = []
        self.usage = {}
        self.tasks = []
        self.artifacts = [
            {"role": "backend", "content": "def demo():\n    return []"},
            {"role": "frontend", "content": "<button>Demo</button>"},
            {"role": "slides", "content": "## One\n## Two\n## Three\n## Four\n## Five\n"},
        ]

    async def create_project(self, name: str, goal: str) -> dict:
        project = {"id": len(self.projects) + 1, "name": name, "goal": goal}
        self.projects.append(project)
        self.usage[project["id"]] = {"cost_usd": 0.0, "tokens_in": 0, "tokens_out": 0}
        return project

    async def get_usage(self, project_id: int) -> dict:
        return self.usage[project_id].copy()

    async def chat(self, project_id: int, agent: str, message: str, model: str = "auto") -> dict:
        self.calls.append((project_id, agent, message, model))
        row = self.routing.get(message)
        if row is not None:
            index = list(self.routing).index(message)
            self.clock.now += [1.0, 3.0, 5.0][index % 3]
            entry = self.models["local"] if row["has_pii"] else self.models["tiers"]["common"][0]
            if model != "auto" and not row["has_pii"]:
                provider, selected = model.split("/", 1)
                entry = {"provider": provider, "model": selected}
            cost = [0.1, 0.2, 0.0][index % 3]
            tier = "advanced" if index == 1 else row["expected_tier"]
            answer = "Answer: " + message
        else:
            self.clock.now += 1.0
            entry = self.models["local"]
            cost, tier = 0.05, "common"
            answer = "".join(
                f"<{item['role']}>{item['content']}</{item['role']}>" for item in self.artifacts
            )
            if "status of" in message or "release marker" in message:
                answer = "unknown"
        self.usage[project_id]["cost_usd"] += cost
        self.usage[project_id]["tokens_in"] += 10
        self.usage[project_id]["tokens_out"] += 20
        return {
            "reply": answer,
            "provider": entry["provider"],
            "model": entry["model"],
            "tier": tier,
            "routed_reason": "fixture",
            "blocked_by": None,
        }

    async def list_tasks(self, project_id: int) -> list[dict]:
        return self.tasks

    async def list_artifacts(self, project_id: int) -> list[dict]:
        return self.artifacts


@pytest.fixture
def experiment(tmp_path: Path) -> SimpleNamespace:
    """Create synthetic model config and datasets for all suites, with no production IDs."""
    local = {"provider": "ollama", "model": "fixture-local"}
    cloud = {"provider": "anthropic", "model": "fixture/cloud"}
    models = {
        "local": local,
        "tiers": {
            "simple": [local],
            "common": [{"provider": "nim", "model": "fixture-common"}],
            "advanced": [cloud],
        },
    }
    model_path = tmp_path / "models.yaml"
    model_path.write_text(yaml.safe_dump(models))
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    routing = [
        {
            "id": "a",
            "prompt": "Simple query",
            "expected_tier": "simple",
            "has_pii": False,
            "reference": "A",
        },
        {
            "id": "b",
            "prompt": "Common query",
            "expected_tier": "common",
            "has_pii": False,
            "reference": "B",
        },
        {
            "id": "c",
            "prompt": "Advanced fake SSN 123-45-6789",
            "expected_tier": "advanced",
            "has_pii": True,
            "reference": "C",
        },
    ]
    checks = {
        "backend": [{"type": "contains_any", "values": ["def "]}],
        "frontend": [{"type": "contains_any", "values": ["<button"]}],
        "slides": [{"type": "min_count", "pattern": "^## ", "count": 5}],
    }
    projects = [{"id": "project", "request": "Build a demo and a pitch", "checks": checks}]
    facts = [
        {
            "id": "fact",
            "kind": "task",
            "agent": "backend",
            "data": {"role": "backend", "title": "Cobalt", "status": "done"},
            "question": "What is the status of Cobalt?",
            "expected": "done",
        }
    ]
    (datasets / "routing.jsonl").write_text("".join(json.dumps(row) + "\n" for row in routing))
    (datasets / "projects.jsonl").write_text("".join(json.dumps(row) + "\n" for row in projects))
    (datasets / "memory_facts.json").write_text(json.dumps(facts))
    clock = _Clock()
    api = _Api(models, clock, routing)
    grades = []

    async def grade(prompt: str, answer: str, reference: str) -> JudgeResult:
        grades.append((prompt, answer, reference))
        return JudgeResult(score=8, rationale="Fixture grade")

    settings = EvalSettings(
        _env_file=None,
        api_base_url="http://fixture-api",
        judge_model="fixture-judge",
        GEMINI_API_KEY=None,
        ANTHROPIC_API_KEY=None,
    )
    options = {
        "api": api,
        "judge_fn": grade,
        "settings": settings,
        "datasets_dir": datasets,
        "models_path": model_path,
        "results_dir": tmp_path / "results",
        "cache_dir": tmp_path / "cache",
        "clock": clock,
        "sleep": clock.sleep,
        "no_prompt": True,
    }
    return SimpleNamespace(
        models=models,
        model_path=model_path,
        api=api,
        clock=clock,
        options=options,
        grades=grades,
        routing=routing,
        checks=checks,
        facts=facts,
    )


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_routing_metrics_and_one_project(experiment: SimpleNamespace) -> None:
    """Measure usage deltas and chat-only latency, including wrong tiers and PII locality."""
    paths = run_benchmark("routing", "router", 1, **experiment.options)
    result = _load(paths[0])
    metrics = result["metrics"]
    assert len(experiment.api.projects) == 1 and len(experiment.api.calls) == 3
    assert metrics["mean_cost_usd"] == pytest.approx(0.1)
    assert metrics["actual_spend_usd"] == pytest.approx(0.3)
    assert metrics["mean_tokens_in"] == 10 and metrics["mean_tokens_out"] == 20
    assert metrics["latency_p50_s"] == 3
    assert metrics["latency_p95_s"] == pytest.approx(4.8)
    assert metrics["pii_local_pct"] == 100
    assert metrics["tier_accuracy_pct"] == pytest.approx(200 / 3)
    assert metrics["mean_judge_score"] == 8
    assert paths[0].with_name("summary.md").exists()


@pytest.mark.parametrize(
    ("mode", "section"), [("always_cloud", "advanced"), ("always_local", "local")]
)
def test_baselines_follow_config_and_model_renames(
    experiment: SimpleNamespace, mode: str, section: str
) -> None:
    """Select both provider and model from a fixture config, even after its IDs change."""
    entry = (
        experiment.models["local"] if section == "local" else experiment.models["tiers"][section][0]
    )
    entry["model"] = "renamed/" + entry["model"]
    experiment.model_path.write_text(yaml.safe_dump(experiment.models))
    result = _load(run_benchmark("routing", mode, 1, limit=1, **experiment.options)[0])
    expected = f"{entry['provider']}/{entry['model']}"
    assert experiment.api.calls[0][3] == expected
    assert result["requested_model"] == expected
    assert result["metrics"]["tier_accuracy_pct"] is None


def test_no_pii_samples_are_na(experiment: SimpleNamespace) -> None:
    """A limited smoke run must not claim 100% locality without a PII sample."""
    result = _load(run_benchmark("routing", "router", 1, limit=2, **experiment.options)[0])
    assert result["sample_size"] == 2
    assert result["metrics"]["pii_local_pct"] is None


def test_cache_reuses_measurements_without_zeroing_query_cost(experiment: SimpleNamespace) -> None:
    """Reuse answers and grades, retain measured latency/cost, and track zero new spend."""
    first = _load(run_benchmark("routing", "router", 1, **experiment.options)[0])
    second = _load(run_benchmark("routing", "router", 1, **experiment.options)[0])
    assert len(experiment.api.calls) == 3 and len(experiment.grades) == 3
    assert first["metrics"]["mean_cost_usd"] == second["metrics"]["mean_cost_usd"]
    assert second["metrics"]["latency_p95_s"] == first["metrics"]["latency_p95_s"]
    assert second["metrics"]["actual_spend_usd"] == 0
    assert second["metrics"]["cache_hits"] == 3
    assert second["metrics"]["judge_cache_hits"] == 3
    assert second["run"] == 2


def test_no_cache_bypasses_both_reads_and_writes(experiment: SimpleNamespace) -> None:
    """Perform fresh calls without replacing existing cached files when bypass is requested."""
    run_benchmark("routing", "router", 1, **experiment.options)
    directory = experiment.options["cache_dir"]
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    result = _load(run_benchmark("routing", "router", 1, no_cache=True, **experiment.options)[0])
    assert len(experiment.api.calls) == 6 and len(experiment.grades) == 6
    assert result["metrics"]["cache_hits"] == 0
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before


def test_model_config_change_invalidates_answer_cache(experiment: SimpleNamespace) -> None:
    """Do not reuse router answers measured with a different model configuration."""
    first = _load(run_benchmark("routing", "router", 1, **experiment.options)[0])
    experiment.models["local"]["model"] = "fixture-renamed-local"
    experiment.model_path.write_text(yaml.safe_dump(experiment.models))
    second = _load(run_benchmark("routing", "router", 1, **experiment.options)[0])
    assert len(experiment.api.calls) == 6
    assert first["model_config_hash"] != second["model_config_hash"]
    assert second["metrics"]["cache_hits"] == 0


def test_judge_failures_are_counted_and_run_continues(experiment: SimpleNamespace) -> None:
    """Keep every case and never substitute a numeric score for judge failure."""

    async def failed_judge(prompt: str, answer: str, reference: str) -> JudgeResult:
        return JudgeResult(error="Fixture parse failure")

    options = {**experiment.options, "judge_fn": failed_judge}
    result = _load(run_benchmark("routing", "router", 1, **options)[0])
    assert len(result["records"]) == 3
    assert result["metrics"]["judge_error_count"] == 3
    assert result["metrics"]["mean_judge_score"] is None
    assert result["status"] == "completed_with_errors"


def test_api_failure_does_not_look_like_free_success(
    experiment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persist failed cases, omit unknown cost, and avoid retaining raw error bodies."""

    async def fail(*args, **kwargs):
        raise ApiError(503, "fixture-sensitive-response")

    monkeypatch.setattr(experiment.api, "create_project", fail)
    path = run_benchmark("routing", "router", 1, **experiment.options)[0]
    result = _load(path)
    assert result["metrics"]["error_count"] == 3
    assert result["metrics"]["mean_cost_usd"] is None
    assert result["metrics"]["actual_spend_usd"] is None
    assert "fixture-sensitive-response" not in path.read_text()


@pytest.mark.parametrize("mode", ["team", "single_agent"])
def test_multiagent_artifacts_and_reply_baseline(experiment: SimpleNamespace, mode: str) -> None:
    """Evaluate team artifacts and the approved three-section direct reply fairly."""
    result = _load(run_benchmark("multiagent", mode, 1, **experiment.options)[0])
    assert result["metrics"]["task_success_rate_pct"] == 100
    assert result["metrics"]["mean_cost_usd"] == pytest.approx(0.05)
    assert experiment.api.calls[0][1] == ("lead" if mode == "team" else "backend")
    assert result["records"][0]["evaluation_source"] == (
        "artifacts" if mode == "team" else "reply_sections"
    )
    if mode == "single_agent":
        assert "<backend>...</backend>" in experiment.api.calls[0][2]


def test_no_artifacts_is_not_vacuous_success(experiment: SimpleNamespace) -> None:
    """Require role-specific output instead of accepting an empty artifact list."""
    assert not check_artifacts(experiment.checks, [])["success"]
    assert not check_artifacts(experiment.checks, experiment.api.artifacts[:1])["success"]


@pytest.mark.parametrize(
    ("content", "rule", "expected"),
    [
        ("abc", {"type": "contains_any", "values": ["x", "b"]}, True),
        ("abc", {"type": "contains_any", "values": ["x"]}, False),
        ("## One\n## Two", {"type": "min_count", "pattern": "^## ", "count": 2}, True),
        ("## One", {"type": "min_count", "pattern": "^## ", "count": 2}, False),
        ("abcd", {"type": "min_length", "chars": 4}, True),
        ("abc", {"type": "min_length", "chars": 4}, False),
    ],
)
def test_machine_checks(content: str, rule: dict, expected: bool) -> None:
    """Apply literal, multiline regex, and inclusive length checks."""
    assert evaluate_check(content, rule) is expected


@pytest.mark.parametrize(
    "rule",
    [
        {"type": "unknown"},
        {"type": "contains_any", "values": []},
        {"type": "min_length", "chars": -1},
        {"type": "min_count", "pattern": "[", "count": 1},
    ],
)
def test_invalid_machine_checks(rule: dict) -> None:
    """Report bad check configuration rather than hiding it as a project failure."""
    with pytest.raises(ValueError):
        evaluate_check("content", rule)


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        ([], 50, None),
        ([2], 95, 2),
        ([1, 2, 3, 4], 50, 2.5),
        ([1, 2, 3, 4], 95, 3.85),
        ([4, 1, 3, 2], 0, 1),
        ([1, 4], 100, 4),
    ],
)
def test_percentiles(values: list[float], p: float, expected: float | None) -> None:
    """Use deterministic interpolation including singleton and empty samples."""
    actual = percentile(values, p)
    assert actual is None if expected is None else actual == pytest.approx(expected)


def test_usage_delta_rejects_missing_or_decreasing_counters() -> None:
    """Missing accounting data must never be silently reported as zero-dollar queries."""
    before = {"cost_usd": 1, "tokens_in": 10, "tokens_out": 20}
    assert usage_delta(before, {"cost_usd": 2, "tokens_in": 12, "tokens_out": 23}) == {
        "cost_usd": 1,
        "tokens_in": 2,
        "tokens_out": 3,
    }
    for after in ({}, {**before, "cost_usd": 0.5}, {**before, "cost_usd": float("nan")}):
        with pytest.raises(ValueError):
            usage_delta(before, after)


def test_polling_uses_three_second_interval_and_timeout() -> None:
    """Bound pending work at ten minutes using a fake clock and no real sleeps."""
    clock = _Clock()
    api = SimpleNamespace(list_tasks=None)

    async def pending(project_id: int) -> list[dict]:
        return [{"status": "doing"}]

    api.list_tasks = pending
    tasks, timed_out = asyncio.run(poll_tasks(api, 1, clock=clock, sleep=clock.sleep))
    assert timed_out and tasks[0]["status"] == "doing"
    assert clock.now == 600
    assert set(clock.sleeps) == {3.0}


def test_memory_seed_skips_undefined_contract_writes(experiment: SimpleNamespace) -> None:
    """Preserve a callable seed step without guessing unsupported HTTP write routes."""
    outcome = asyncio.run(seed(experiment.api, experiment.facts))
    assert outcome["steps"][0]["status"] == "skipped"
    assert "write endpoint" in outcome["steps"][0]["reason"]
    result = _load(run_benchmark("memory", "with_state", 1, **experiment.options)[0])
    assert result["status"] == "skipped"
    assert result["metrics"]["recall_pct"] is None
    assert result["metrics"]["asked_count"] == 0
    assert result["metrics"]["skipped_count"] == 1


def test_memory_with_state_and_fresh_baseline(
    experiment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify operator-confirmed recall and contrast an independent fresh project."""
    api = experiment.api
    stored = set()

    async def create_task(project_id: int, **data) -> dict:
        stored.add(project_id)
        return {"id": 7, **data}

    async def answer(project_id: int, agent: str, message: str, model: str = "auto") -> dict:
        return {"reply": "DONE" if project_id in stored else "unknown"}

    monkeypatch.setattr(api, "create_task", create_task, raising=False)
    monkeypatch.setattr(api, "chat", answer)
    confirmed = Mock(return_value="")
    with_state = asyncio.run(run_memory(api, "with_state", experiment.facts, input_fn=confirmed))
    baseline = asyncio.run(run_memory(api, "no_state", experiment.facts))
    assert with_state["restart_confirmed"]
    assert with_state["metrics"]["recall_pct"] == 100
    assert baseline["metrics"]["recall_pct"] == 0
    assert with_state["project_id"] != baseline["project_id"]
    confirmed.assert_called_once()


def test_all_mode_runs_every_baseline(experiment: SimpleNamespace) -> None:
    """Run seven suite/mode combinations with the approved all-mode orchestration."""
    paths = run_benchmark("all", "all", 1, limit=1, **experiment.options)
    assert {(data["suite"], data["mode"]) for data in map(_load, paths)} == {
        ("routing", "router"),
        ("routing", "always_cloud"),
        ("routing", "always_local"),
        ("multiagent", "team"),
        ("multiagent", "single_agent"),
        ("memory", "with_state"),
        ("memory", "no_state"),
    }


@pytest.mark.parametrize(
    ("suite", "mode", "runs", "limit"),
    [
        ("all", "router", 1, None),
        ("routing", "team", 1, None),
        ("routing", "router", 0, None),
        ("routing", "router", 1, 0),
    ],
)
def test_invalid_run_arguments_fail_before_http(
    experiment: SimpleNamespace, suite: str, mode: str, runs: int, limit: int | None
) -> None:
    """Reject invalid combinations and counts without creating projects."""
    with pytest.raises(ValueError):
        run_benchmark(suite, mode, runs, limit, **experiment.options)
    assert experiment.api.projects == []


def test_shipped_dataset_counts_and_limit_three(experiment: SimpleNamespace) -> None:
    """Validate the 50/8/10 corpus and execute the three-prompt smoke size offline."""
    directory = Path(harness.__file__).parent / "datasets"
    routing = [json.loads(line) for line in (directory / "routing.jsonl").read_text().splitlines()]
    non_pii = [row for row in routing if not row["has_pii"]]
    assert len(routing) == 50 and len(non_pii) == 40
    assert Counter(row["expected_tier"] for row in non_pii) == {
        "simple": 14,
        "common": 14,
        "advanced": 12,
    }
    assert len((directory / "projects.jsonl").read_text().splitlines()) == 8
    facts = json.loads((directory / "memory_facts.json").read_text())
    assert Counter(fact["kind"] for fact in facts) == {"task": 3, "decision": 4, "artifact": 3}
    options = {**experiment.options, "datasets_dir": directory}
    result = _load(run_benchmark("routing", "router", 1, limit=3, **options)[0])
    assert result["sample_size"] == len(result["records"]) == 3


def test_cache_keys_corruption_and_disabled_cache(tmp_path: Path) -> None:
    """Separate every key component and bypass malformed, old, or disabled entries."""
    values = ("routing", "router", "fixture-model", "prompt")
    keys = {cache_key(*values)}
    for index in range(4):
        changed = list(values)
        changed[index] += "-different"
        keys.add(cache_key(*changed))
    assert len(keys) == 5
    cache = Cache(tmp_path / "cache")
    assert cache.get(*values) is None
    cache.put(*values, {"answer": "fixture"})
    assert cache.get(*values) == {"answer": "fixture"}
    path = cache.directory / f"{cache_key(*values)}.json"
    path.write_text("invalid JSON")
    assert cache.get(*values) is None
    disabled = Cache(tmp_path / "disabled", enabled=False)
    disabled.put(*values, {"answer": "not written"})
    assert disabled.get(*values) is None and not disabled.directory.exists()


def test_cli_delegates_flags_and_reports_outputs(
    experiment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Keep the documented command usable without making real API or SDK calls."""
    paths = run_benchmark("routing", "router", 1, limit=3, **experiment.options)
    run = Mock(return_value=paths)
    monkeypatch.setattr(harness, "run_benchmark", run)
    assert (
        harness.main(
            [
                "--suite",
                "routing",
                "--mode",
                "router",
                "--runs",
                "1",
                "--limit",
                "3",
                "--no-cache",
                "--no-prompt",
            ]
        )
        == 0
    )
    run.assert_called_once_with("routing", "router", 1, 3, no_cache=True, no_prompt=True)
    assert "summary.md" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("method", "path", "function", "args", "payload"),
    [
        ("GET", "/health", "health", (), {"status": "ok"}),
        ("GET", "/ready", "ready", (), {"status": "ready"}),
        ("GET", "/models", "list_models", (), []),
        ("POST", "/projects", "create_project", ("Fixture", "Goal"), {"id": 1}),
        ("GET", "/projects/1", "get_project", (1,), {"id": 1}),
        ("GET", "/projects/1/tasks", "list_tasks", (1,), []),
        ("GET", "/projects/1/artifacts", "list_artifacts", (1,), []),
        ("GET", "/projects/1/decisions", "list_decisions", (1,), []),
        ("GET", "/projects/1/messages?agent=backend", "list_messages", (1, "backend"), []),
        ("GET", "/projects/1/usage", "get_usage", (1,), {"cost_usd": 0}),
        ("POST", "/projects/1/chat", "chat", (1, "backend", "Hello"), {"reply": "Fixture"}),
    ],
)
def test_http_contract(
    respx_mock: respx.MockRouter,
    method: str,
    path: str,
    function: str,
    args: tuple,
    payload: dict | list,
) -> None:
    """Use contract paths, preserve JSON, and keep chat and ordinary timeout values distinct."""
    route = respx_mock.route(method=method, url="https://fixture.test" + path).respond(
        200, json=payload
    )

    async def call():
        client = ApiClient("https://fixture.test")
        try:
            return await getattr(client, function)(*args)
        finally:
            await client.close()

    assert asyncio.run(call()) == payload
    request = route.calls.last.request
    assert set(request.extensions["timeout"].values()) == {180.0 if function == "chat" else 10.0}
    if function == "chat":
        assert json.loads(request.content) == {
            "agent": "backend",
            "message": "Hello",
            "model": "auto",
        }


def test_http_429_and_unavailable_are_distinct(respx_mock: respx.MockRouter) -> None:
    """Normalize G4 replies and preserve other HTTP failures without external requests."""
    respx_mock.post("https://fixture.test/projects/1/chat").respond(
        429, json={"block_reason": "Wait"}
    )
    respx_mock.get("https://fixture.test/ready").respond(503, json={"status": "db_unavailable"})

    async def call():
        client = ApiClient("https://fixture.test")
        try:
            assert (await client.chat(1, "backend", "Hello"))["blocked_by"] == "G4"
            with pytest.raises(ApiError) as error:
                await client.ready()
            assert error.value.status == 503
        finally:
            await client.close()

    asyncio.run(call())


@pytest.mark.parametrize("malformed", [{}, {"reply": None}])
def test_structurally_invalid_answer_cache_is_a_miss(
    experiment: SimpleNamespace, malformed: dict
) -> None:
    """Do not let a valid JSON but unusable cache entry poison every repeated run."""
    cache = Cache(experiment.options["cache_dir"])
    cache.put(
        "routing:answer",
        "router",
        "auto",
        experiment.routing[0]["prompt"],
        {
            "model_config_hash": harness._fingerprint(experiment.models),
            "api_base_url": experiment.options["settings"].api_base_url,
            "response": malformed,
            "latency_s": 1,
            "cost_usd": 0.1,
            "tokens_in": 1,
            "tokens_out": 1,
            "origin_project_id": 99,
            "measured_at": "fixture",
        },
    )
    result = _load(run_benchmark("routing", "router", 1, limit=1, **experiment.options)[0])
    assert result["status"] == "completed"
    assert result["metrics"]["cache_hits"] == 0
    assert len(experiment.api.calls) == 1


def test_polling_stops_at_terminal_state() -> None:
    """Observe pending transitions and stop after completion without sleeping ten minutes."""
    clock = _Clock()
    responses = iter([[{"status": "todo"}], [{"status": "doing"}], [{"status": "done"}]])

    async def tasks(project_id: int) -> list[dict]:
        return next(responses)

    values, timed_out = asyncio.run(
        poll_tasks(SimpleNamespace(list_tasks=tasks), 1, clock=clock, sleep=clock.sleep)
    )
    assert not timed_out and values == [{"status": "done"}]
    assert clock.sleeps == [3.0, 3.0]


def test_timed_out_project_cannot_succeed(experiment: SimpleNamespace) -> None:
    """Fail a stuck project even when its available artifacts happen to pass all checks."""
    experiment.api.tasks = [{"status": "doing"}]
    result = _load(run_benchmark("multiagent", "team", 1, **experiment.options)[0])
    assert result["records"][0]["timed_out"]
    assert not result["records"][0]["success"]
    assert result["metrics"]["error_count"] == 1
    assert result["metrics"]["task_success_rate_pct"] == 0
    assert result["status"] == "completed_with_errors"


def test_no_prompt_never_claims_confirmed_restart(
    experiment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep no-prompt smoke measurements separate from proof of persistence after restart."""

    async def write(project_id: int, **data) -> dict:
        return {"id": 1}

    monkeypatch.setattr(experiment.api, "create_task", write, raising=False)
    confirm = Mock(side_effect=AssertionError("Must not prompt"))
    result = asyncio.run(
        run_memory(experiment.api, "with_state", experiment.facts, no_prompt=True, input_fn=confirm)
    )
    assert result["metrics"]["asked_count"] == 1
    assert not result["restart_confirmed"]
    assert any("Restart was not confirmed" in note for note in result["notes"])
    confirm.assert_not_called()
